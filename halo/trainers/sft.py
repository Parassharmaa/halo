"""TRL's SFTTrainer under the trainer spine, with tree packing, router aux-loss weighting, the CP loss and its own loss
metrics, folded across the world once per log."""

import functools
import inspect
import logging
from functools import cached_property
from types import SimpleNamespace
from typing import ClassVar

import datasets
import torch
from transformers import Trainer
from trl import SFTTrainer
from trl.trainer.utils import entropy_from_logits

from halo.distributed.context_parallel.sequence_chunks import cp_local_targets, cp_shift_against_full_labels
from halo.env import env_flag
from halo.kernels.chunked_head_ce import chunked_frozen_head_ce, warm_chunked_head_ce
from halo.kernels.launch_bound import is_launch_bound
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.model_loading.liger.cross_entropy import FusedHeadLossUnavailable, fused_head_loss
from halo.model_loading.tokenizer_setup import resolve_tokenizer
from halo.models.adaptive_checkpointing import AdaptiveCheckpointingController
from halo.models.attention.tree_plan import TREE_ATTENTION_KEY
from halo.models.families.muse_glimmer import install_muse_glimmer_lora_fast_path
from halo.models.head_transform import resolve_head_transform
from halo.models.introspection.module_tree import hidden_state_backbone
from halo.models.introspection.unwrapping import base_transformers_model
from halo.models.moe.balancing import expert_load_token_weights
from halo.models.moe.config_fields import has_routed_experts, require_router_aux_loss_coef
from halo.models.mtp.acceptance import MTP_ACCEPTANCE_GREEDY, MTP_ACCEPTANCE_TV, MTP_SCORED_POSITIONS, MTP_TOP1
from halo.models.peft_fast_lora import install_fast_lora_forwards
from halo.runtime.ranks import is_global_main_process
from halo.trainers.construction.ctor_slots import get_ctor_arg, get_ctor_config, resolve_ctor_positions
from halo.trainers.construction.trainer_rules import reject_cp_packed_collator, reject_multi_document_collator
from halo.trainers.distributed_trainer import DistributedTrainerMixin
from halo.trainers.hidden_state_forward import HiddenStateForwardMixin
from halo.trainers.metrics.world_metrics import WorldMetrics

logger = logging.getLogger(__name__)

# Row counts the fused head loss is warmed at: Triton keys an integer argument on its divisibility by 16.
_WARM_ROWS = (16, 17)
_CTOR_POSITIONS = resolve_ctor_positions(SFTTrainer, "model", "args", "data_collator", "train_dataset")


def _hand_trl_a_row_stand_in(ctor_args: tuple, kwargs: dict) -> tuple[tuple, dict, torch.utils.data.Dataset | None]:
    """``(ctor_args, kwargs, rows)``: a map-style torch dataset of collated rows (the token mix) swapped for a one-row
    ``datasets.Dataset`` of its first row, and the dataset to restore after the base init, else ``rows`` None. TRL
    type-checks ``train_dataset`` against the ``datasets`` classes before it reads ``skip_prepare_dataset``, under
    which it reads only the first row's keys."""
    rows = get_ctor_arg(ctor_args, kwargs, "train_dataset", _CTOR_POSITIONS)
    if not isinstance(rows, torch.utils.data.Dataset) or isinstance(
        rows, datasets.Dataset | torch.utils.data.IterableDataset
    ):
        return ctor_args, kwargs, None
    training_args = get_ctor_config(ctor_args, kwargs, _CTOR_POSITIONS)
    if not (getattr(training_args, "dataset_kwargs", None) or {}).get("skip_prepare_dataset"):
        raise ValueError(
            f"train_dataset is a map-style {type(rows).__name__} of collated rows, which TRL's dataset preparation "
            "cannot map over. Pass it with dataset_kwargs={'skip_prepare_dataset': True}, as disable_trl_dataset_prep "
            "sets."
        )
    stand_in = datasets.Dataset.from_list([rows[0]])
    if "train_dataset" in kwargs:
        return ctor_args, {**kwargs, "train_dataset": stand_in}, rows
    slot = _CTOR_POSITIONS["train_dataset"]
    return (*ctor_args[:slot], stand_in, *ctor_args[slot + 1 :]), kwargs, rows


def _replace_chunked_nll_loss_type(training_args) -> None:
    """TRL defaults an unset ``loss_type`` to ``chunked_nll`` when ``use_liger_kernel`` is off, whose forward projects
    ``lm_head`` itself: it skips the family's head transform, the router aux loss and the logits a subclass's loss
    reads."""
    if training_args is None or getattr(training_args, "loss_type", None) != "chunked_nll":
        return
    if is_global_main_process():
        logger.warning(
            "Setting loss_type to 'nll': TRL's 'chunked_nll' replaces the model's forward with its own lm_head "
            "projection, which skips the family's head transform and the router aux loss."
        )
    training_args.loss_type = "nll"


@torch.no_grad()
def _record_loss_metrics(
    metrics: WorldMetrics, outputs, inputs, labels, cp_shard: tuple[int, int] | None, *, training: bool
) -> None:
    """No collective and no host read. ``cp_shard`` is ``(cp_rank, cp_size)`` when the forward covers its chunk alone;
    a non-final rank's last position then predicts the next chunk's first token, as in the loss."""
    logits = getattr(outputs, "logits", None)
    if labels is not None and logits is not None:
        if cp_shard is not None:
            shift_logits, shift_labels = cp_shift_against_full_labels(logits, labels, *cp_shard)
        else:
            # Prompt-learning adapters prepend virtual-token logits the labels do not cover.
            shift_logits, shift_labels = logits[:, logits.size(1) - labels.size(1) : -1], labels[:, 1:]
        mask = shift_labels != LABEL_IGNORE_INDEX
        tokens = mask.sum()
        metrics.fraction("mean_token_accuracy", ((shift_logits.argmax(dim=-1) == shift_labels) & mask).sum(), tokens)
        metrics.fraction("entropy", (entropy_from_logits(shift_logits) * mask).sum(), tokens)
    elif labels is not None and getattr(outputs, "token_accuracy", None) is not None:
        targets = labels[:, 1:] if cp_shard is None else cp_local_targets(labels, *cp_shard)
        tokens = (targets != LABEL_IGNORE_INDEX).sum()
        metrics.fraction("mean_token_accuracy", outputs.token_accuracy * tokens, tokens)
    # The whole batch on every rank, padding-free rows by their length: the flush divides the world sum by the ranks
    # sharing a batch. Only train advances the run's counter; eval contributes a structural zero.
    attention_mask = inputs.get("attention_mask")
    attended = attention_mask.sum() if attention_mask is not None else inputs["input_ids"].numel()
    metrics.sum("attended_tokens", attended * int(training))

    aux_loss = getattr(outputs, "aux_loss", None)
    if aux_loss is not None:
        # mean(): a family whose aux loss arrives per layer must still record one value.
        metrics.fraction("aux_loss", aux_loss.detach().mean(), 1)

    mtp_split = getattr(outputs, "mtp_loss_split", None)
    if mtp_split is not None:
        metrics.fraction("ntp_ce", mtp_split.next_token_sum, mtp_split.next_token_targets)
        metrics.fraction("mtp_ce", mtp_split.head_sum, mtp_split.head_targets)

    acceptance = getattr(outputs, "mtp_acceptance", None)
    if acceptance is not None:
        metrics.fraction(MTP_ACCEPTANCE_TV, acceptance.overlap_sum, acceptance.positions)
        metrics.fraction(MTP_ACCEPTANCE_GREEDY, acceptance.greedy_sum, acceptance.positions)
        metrics.fraction(MTP_TOP1, acceptance.top1_sum, acceptance.positions)
        metrics.sum(MTP_SCORED_POSITIONS, acceptance.positions)


class DistributedSFTTrainer(HiddenStateForwardMixin, DistributedTrainerMixin, SFTTrainer):
    SUPPORTS_CP = True
    SUPPORTS_HYBRID_CP = True
    # Canonical last-stage loss; the PP-incompatible knobs are rejected in _split_pipeline_stage.
    PP_REFUSAL = None
    SUPPORTS_LOWP_PRECISION = True
    SUPPORTS_NATIVE_LOWP = True
    # Forwards with ``labels``, so ``*ForCausalLM.forward`` folds the router aux loss into outputs.loss.
    ROUTER_AUX_LOSS_ADDED_BY = "model_forward"
    # False lets loss-only eval take Liger's fused-CE ``skip_logits`` path; a subclass whose loss reads
    # ``outputs.logits`` must flip it (lce_forward returns None there, and raises without labels).
    LOSS_READS_LOGITS: ClassVar[bool] = False
    # False for a subclass whose own loss records none of the loss metrics below: their per-log flush would be a
    # world collective carrying nothing.
    RECORDS_LOSS_METRICS: ClassVar[bool] = True
    # ``(backbone, fused CE)`` when the training loss skips the logits; set at construction.
    _fused_head_loss = None
    _fused_head_runs_launch_bound: bool = False
    _adaptive_gc = None

    def __init__(self, *args, **kwargs):
        _replace_chunked_nll_loss_type(get_ctor_config(args, kwargs, _CTOR_POSITIONS))
        kwargs = self._init_distributed_config(kwargs, ctor_args=args, ctor_positions=_CTOR_POSITIONS)
        collator = get_ctor_arg(args, kwargs, "data_collator", _CTOR_POSITIONS)
        reject_cp_packed_collator(collator, is_cp_mode=self.parallelism_config.is_cp_mode)
        args, kwargs, rows = _hand_trl_a_row_stand_in(args, kwargs)
        super().__init__(*args, **kwargs)
        if rows is not None:
            # Every loader reads the dataset from here at train time; the base init kept the stand-in.
            self.train_dataset = rows
        # On the model the base built, so a model id handed to the constructor is checked too.
        reject_multi_document_collator(collator, getattr(self.model, "config", None))
        if self.parallelism_config.is_cp_mode:
            # The CP loss is its own mean: HF's num_items_in_batch scaling would inflate it cp_size x.
            self.model_accepts_loss_kwargs = False
        self._configure_distributed_modes()
        # Only on this class's own loss: a subclass's loss is validated with neither path.
        if type(self).compute_loss is DistributedSFTTrainer.compute_loss and isinstance(self.model, torch.nn.Module):
            if self.accelerator.num_processes == 1 and self.args.n_gpu <= 1:
                install_muse_glimmer_lora_fast_path(
                    self.model, gradient_checkpointing=bool(getattr(self.args, "gradient_checkpointing", False))
                )
            install_fast_lora_forwards(self.model)
            self._fused_head_loss = self._resolve_fused_head_loss()
            self._adaptive_gc = AdaptiveCheckpointingController.create(self.model, self.args, self.accelerator)

        self._loss_metrics = {"train": WorldMetrics(), "eval": WorldMetrics()}

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """Under CP, the wrapper's loss on this rank's chunk. Metrics are recorded for the once-per-log flush, where
        TRL gathers and reads them per micro-batch."""
        self._warn_once_on_empty_labels(inputs)
        prediction_loss_only = inputs.pop("_prediction_loss_only", None)
        inputs["use_cache"] = False
        if self._adaptive_gc is not None:
            self._adaptive_gc.prepare_step(inputs, training=model.training)
        config = self.parallelism_config
        cp_shard = (self.cp_config.cp_rank, config.cp_size) if config.is_cp_mode else None
        if cp_shard is not None:
            self._pad_to_cp_multiple(inputs)
        # Set aside: HF pops the labels under a label smoother or a compute_loss_func.
        labels = inputs.get("labels")
        if cp_shard is not None:
            # No num_items_in_batch: per-token loss scaling is wrong under CP.
            loss, outputs = Trainer.compute_loss(self, model, inputs, return_outputs=True)
        elif self._uses_fused_head_loss(model, inputs, labels):
            loss, outputs = self._compute_fused_head_loss(model, inputs, labels, num_items_in_batch)
        else:
            self._add_trl_forward_inputs(inputs, prediction_loss_only)
            tree_plan = inputs.get(TREE_ATTENTION_KEY)
            with expert_load_token_weights(None if tree_plan is None else tree_plan["leaf_count"]):
                loss, outputs = Trainer.compute_loss(
                    self, model, inputs, return_outputs=True, num_items_in_batch=num_items_in_batch
                )
            loss = self._weigh_router_aux_loss(model, loss, outputs, num_items_in_batch)
        training = self.model.training
        _record_loss_metrics(
            self._loss_metrics["train" if training else "eval"], outputs, inputs, labels, cp_shard, training=training
        )
        return (loss, outputs) if return_outputs else loss

    def _resolve_fused_head_loss(self):
        """``(backbone, fused CE)`` where the training loss can come from the backbone's last hidden state through
        a fused linear cross-entropy on the supervised positions alone, with no ``[tokens, vocab]`` logits: one
        process, a dense model, the plain ``nll`` loss and nothing that reads logits, the router aux loss or the MTP
        term. Else ``None``, with the reason logged once. Warms the kernels it will run."""
        args = self.args
        base = base_transformers_model(self.model)
        refusals = {
            "HALO_FUSED_SFT_HEAD_LOSS=0": not env_flag("HALO_FUSED_SFT_HEAD_LOSS", True),
            "use_liger_kernel fuses the loss already": args.use_liger_kernel,
            f"loss_type {args.loss_type!r}": args.loss_type != "nll",
            "more than one process": self.accelerator.num_processes > 1 or args.n_gpu > 1,
            "a routed-expert model, whose forward adds the router aux loss": has_routed_experts(base.config),
            "mtp_loss_weight": bool(getattr(args, "mtp_loss_weight", 0)),
            "a label smoother or compute_loss_func": self.label_smoother is not None
            or self.compute_loss_func is not None,
            "a subclass whose loss reads the logits": self.LOSS_READS_LOGITS or self.aux_loss_enabled,
        }
        refused = [reason for reason, applies in refusals.items() if applies]
        backbone = hidden_state_backbone(base)
        if not refused and (backbone is None or backbone is base):
            refused.append(f"{type(base).__name__} has no separate backbone")
        if not refused:
            try:
                fused = fused_head_loss(base)
            except FusedHeadLossUnavailable as error:
                refused.append(str(error))
        if refused:
            logger.info(f"SFT loss runs on full logits: {'; '.join(refused)}")
            return None
        head = base.get_output_embeddings()
        frozen = not head.weight.requires_grad
        transform = resolve_head_transform(base)
        if (
            frozen
            and head.bias is None
            and head.weight.is_cuda
            and head.weight.dtype in (torch.bfloat16, torch.float16)
            and transform.vocab_size is None
        ):
            logit_scale = float(transform.logit_scale) if transform.logit_scale is not None else 1.0
            softcap = float(transform.softcap) if transform.softcap is not None else 0.0
            with torch.enable_grad():
                warm_chunked_head_ce(
                    head.weight.device,
                    head.weight.dtype,
                    head.weight.shape[0],
                    head.weight.shape[1],
                    softcap=softcap,
                )
            self._fused_head_runs_launch_bound = True
            logger.info("SFT loss runs on the supervised positions through the chunked frozen-head CE")

            def _chunked_ce(hidden: torch.Tensor, targets: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                scaled = transform.scale_hidden(hidden)
                return chunked_frozen_head_ce(
                    scaled, head.weight.detach(), targets, logit_scale=logit_scale, softcap=softcap
                )

            return backbone, _chunked_ce
        if head.weight.is_cuda:
            with torch.enable_grad():
                self._warm_fused_head_loss(fused, head, frozen)
        logger.info("SFT loss runs on the supervised positions through the fused head loss")
        return backbone, functools.partial(fused, frozen_head=frozen)

    @staticmethod
    def _warm_fused_head_loss(fused, head, frozen: bool) -> None:
        for rows in _WARM_ROWS:
            hidden = torch.zeros(rows, head.in_features, dtype=head.weight.dtype, device=head.weight.device)
            hidden.requires_grad_(True)
            targets = torch.zeros(rows, dtype=torch.long, device=head.weight.device)
            ce_sum, _ = fused(hidden, targets, frozen_head=frozen)
            torch.autograd.grad(ce_sum, hidden)

    def _uses_fused_head_loss(self, model, inputs, labels) -> bool:
        """Training batches only: eval keeps the logits its metrics and ``prediction_step`` read, and a launch-bound
        micro-batch (unless the 2,048-row chunked head CE is active), a tree plan, image inputs or rows off the GPU
        keep the stock forward."""
        return (
            self._fused_head_loss is not None
            and model.training
            and labels is not None
            and (self._fused_head_runs_launch_bound or not is_launch_bound(labels.numel()))
            and TREE_ATTENTION_KEY not in inputs
            and not any(key.startswith("pixel_values") for key in inputs)
            and inputs["input_ids"].is_cuda
        )

    def _compute_fused_head_loss(self, model, inputs, labels, num_items_in_batch):
        """The backbone forward, then the fused head loss over the supervised positions, normalized as the model's own
        loss is: by ``num_items_in_batch`` when the model takes it, else by the supervised count."""
        backbone, fused = self._fused_head_loss
        backbone_inputs = {key: value for key, value in inputs.items() if key not in ("labels", "logits_to_keep")}
        hidden = self._redirect_hidden_state_forward(
            model,
            self.accelerator.unwrap_model(model),
            functools.partial(self._backbone_last_hidden_state, backbone),
            **backbone_inputs,
        )
        shift_labels = labels[:, 1:].reshape(-1)
        supervised = (shift_labels != LABEL_IGNORE_INDEX).nonzero(as_tuple=True)[0]
        if supervised.numel() == 0:
            loss = hidden.sum() * 0.0
            return loss, SimpleNamespace(loss=loss, logits=None, token_accuracy=None)
        targets = shift_labels.index_select(0, supervised)
        ce_sum, predicted = fused(hidden[:, :-1].reshape(-1, hidden.shape[-1]).index_select(0, supervised), targets)
        normalizer = num_items_in_batch if num_items_in_batch is not None and self.model_accepts_loss_kwargs else None
        loss = ce_sum / (targets.numel() if normalizer is None else normalizer)
        accuracy = (predicted == targets).float().mean()
        return loss, SimpleNamespace(loss=loss, logits=None, token_accuracy=accuracy)

    def _add_trl_forward_inputs(self, inputs, prediction_loss_only: bool | None) -> None:
        """The forward inputs ``SFTTrainer.compute_loss`` adds: router logits where TRL weighs the aux loss and, under
        Liger, the skip-logits verdict, token accuracy and DFT's token scaling."""
        if self.aux_loss_enabled:
            inputs["output_router_logits"] = True
        if self.args.use_liger_kernel:
            inputs["skip_logits"] = (
                self.model.training
                or self.args.prediction_loss_only
                or (
                    self.compute_metrics is None
                    and self.preprocess_logits_for_metrics is None
                    and prediction_loss_only is not False
                )
            )
            inputs["return_token_accuracy"] = True
            inputs["use_token_scaling"] = self.args.loss_type == "dft"

    def _pad_to_cp_multiple(self, inputs) -> None:
        """Pad sequence columns in place to a multiple of ``cp_size``, with the tokenizer's pad id (never vocabulary
        token 0) on ``input_ids`` and the ignore index on ``labels``."""
        cp_size = self.parallelism_config.cp_size
        labels = inputs.get("labels")
        if labels is None or labels.shape[1] % cp_size == 0:
            return
        pad_len = cp_size - labels.shape[1] % cp_size
        pad_token_id = resolve_tokenizer(self.processing_class).pad_token_id
        if pad_token_id is None:
            raise ValueError(
                "Context parallelism pads every sequence to a multiple of "
                "context_parallel_size and needs the tokenizer's pad_token_id; the "
                "processing_class passed to the trainer has none. Set one (commonly the "
                "EOS token) rather than padding with vocabulary token 0."
            )
        fills = {"input_ids": pad_token_id, "labels": LABEL_IGNORE_INDEX, "attention_mask": 0, "position_ids": 0}
        for key, fill in fills.items():
            if key in inputs:
                inputs[key] = torch.nn.functional.pad(inputs[key], (0, pad_len), value=fill)

    def _weigh_router_aux_loss(self, model, loss, outputs, num_items_in_batch):
        """``coef x mean(aux)`` per optimizer step, ``coef x aux`` in an eval batch; HF's ``num_items_in_batch`` path
        would weigh the aux mean ``processes x accumulation`` times. The forward adds the term only when handed labels,
        which HF withholds under a label smoother or ``compute_loss_func``; it is then added here alone."""
        aux = outputs.get("aux_loss") if isinstance(outputs, dict) else None
        if aux is None or num_items_in_batch is None:
            return loss
        weighted = require_router_aux_loss_coef(base_transformers_model(model).config) * aux.to(loss.dtype)
        forward_added = weighted if self.label_smoother is None and self.compute_loss_func is None else 0.0
        target = weighted / self.current_gradient_accumulation_steps if model.training else weighted
        # The factor Trainer.compute_loss multiplies a loss by on the num_items_in_batch path.
        if not self.args.average_tokens_across_devices:
            hf_loss_scale = 1
        elif self.args.n_gpu > 1:
            hf_loss_scale = self.args.n_gpu
        else:
            hf_loss_scale = self.accelerator.num_processes // self.get_tp_size()
        return loss - forward_added * hf_loss_scale + target

    def log(self, logs: dict[str, float], start_time: float | None = None):
        """Fold the deferred loss-metric sums into ``_metrics`` before the base trainer averages them."""
        self._drain_loss_metrics()
        super().log(logs, start_time)

    def _drain_loss_metrics(self):
        """COLLECTIVE outside PP. A window with no loss forward anywhere emits nothing rather than a 0.0 accuracy. PP
        records nothing here, so it skips the flush, as does a subclass with :attr:`RECORDS_LOSS_METRICS` off."""
        if self._pp_runner is not None or not self.RECORDS_LOSS_METRICS:
            return
        mode = "train" if self.model.training else "eval"
        world = self._loss_metrics[mode].flush()
        if not world:
            return
        # Every rank records its whole batch, which the ranks of a TP/ETP/CP group share.
        attended = int(world.pop("attended_tokens")) // self.parallelism_config.non_dp_replication_factor
        self._total_train_tokens += attended
        self._metrics[mode]["num_attended_tokens_seen"] = [self._total_train_tokens]
        for key, value in world.items():
            self._metrics[mode][key].append(value)

    @cached_property
    def _forward_accepts_skip_logits(self) -> bool:
        """Whether forward was patched with Liger ``lce_forward``; read at the first eval step, so both the class-level
        patch and TRL's instance-level re-application are visible."""
        model = self._top_level_model()
        try:
            return "skip_logits" in inspect.signature(model.forward).parameters
        except (TypeError, ValueError):
            return False

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        """Route loss-only eval through Liger's fused CE rather than materialize full ``[B, S, vocab]`` fp32 logits;
        every other clause names a consumer that still needs real logits."""
        if (
            prediction_loss_only
            and not self.LOSS_READS_LOGITS
            and not self.parallelism_config.is_cp_mode
            and self.args.use_liger_kernel
            and "skip_logits" not in inputs
            and inputs.get("labels") is not None
            and self._forward_accepts_skip_logits
        ):
            inputs = {**inputs, "skip_logits": True}
        return super().prediction_step(model, inputs, prediction_loss_only, ignore_keys=ignore_keys)
