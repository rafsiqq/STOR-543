# builtin
from math import isfinite
from typing import Any

# external
import torch
from torch import nn
from torch.optim import AdamW, Optimizer

# internal
from src.rl.experience import SearchBatch


class SearchBatchLearner:
    def __init__(
        self,
        model: nn.Module,
        *,
        learning_rate: float = 0.001,
        weight_decay: float = 0.0001,
        value_loss_weight: float = 1.0,
        max_grad_norm: float | None = None,
        optimizer: Optimizer | None = None,
    ):
        if not isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("Learning rate must be finite and positive")
        if not isfinite(weight_decay) or weight_decay < 0:
            raise ValueError("Weight decay must be finite and nonnegative")
        if not isfinite(value_loss_weight) or value_loss_weight <= 0:
            raise ValueError("Value loss weight must be finite and positive")
        if max_grad_norm is not None and (not isfinite(max_grad_norm) or max_grad_norm <= 0):
            raise ValueError("Gradient clipping requires a finite positive maximum norm")
        self.model = model
        self.parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
        if not self.parameters:
            raise ValueError("Search batch learning requires trainable model parameters")
        self.optimizer = optimizer if optimizer is not None else AdamW(
            self.parameters, lr=learning_rate, weight_decay=weight_decay
        )
        owned = [parameter for group in self.optimizer.param_groups for parameter in group["params"]]
        if len(owned) != len({id(parameter) for parameter in owned}):
            raise ValueError("Optimizer must not contain duplicate parameters")
        if {id(parameter) for parameter in owned} != {id(parameter) for parameter in self.parameters}:
            raise ValueError("Optimizer must own the model's trainable parameters exactly once")
        self.value_loss_weight = value_loss_weight
        self.max_grad_norm = max_grad_norm
        self.updates = 0

    def update(self, batch: SearchBatch) -> dict[str, float]:
        self._validate_batch(batch)
        self.model.train()
        prediction = self.model(batch.observations)
        if prediction.policy_logits is None or prediction.values is None:
            raise ValueError("Search batch learning requires policy and value heads")
        logits, values = prediction.policy_logits, prediction.values
        if logits.shape != batch.policy_targets.shape or values.shape != batch.outcomes.shape:
            raise ValueError("Model policy and value shapes must match the batch targets")
        if not torch.isfinite(logits[batch.legal_masks]).all().item() or not torch.isfinite(values).all().item():
            raise ValueError("Model predictions must be finite on legal actions and values")
        log_probabilities = logits.masked_fill(~batch.legal_masks, -torch.inf).log_softmax(dim=-1)
        log_probabilities = log_probabilities.masked_fill(~batch.legal_masks, 0.0)
        policy_loss = -(batch.policy_targets.detach() * log_probabilities).sum(dim=-1).mean()
        value_loss = (values - batch.outcomes.detach()).square().mean()
        loss = policy_loss + self.value_loss_weight * value_loss
        if not torch.isfinite(loss).item():
            raise ValueError("Search batch loss must be finite")
        mean_value = values.detach().mean().item()
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradient_norm = nn.utils.clip_grad_norm_(
            self.parameters,
            self.max_grad_norm if self.max_grad_norm is not None else float("inf"),
            error_if_nonfinite=True,
        )
        self.optimizer.step()
        self.updates += 1
        with torch.no_grad():
            probabilities = log_probabilities.exp().masked_fill(~batch.legal_masks, 0.0)
            entropy = -(probabilities * log_probabilities).sum(dim=-1).mean()
        return {
            "updated": 1.0,
            "loss": loss.detach().item(),
            "policy_loss": policy_loss.detach().item(),
            "value_loss": value_loss.detach().item(),
            "policy_entropy": entropy.item(),
            "value": mean_value,
            "target": batch.outcomes.detach().mean().item(),
            "gradient_norm": gradient_norm.item(),
            "batch_size": float(batch.outcomes.numel()),
        }

    def _validate_batch(self, batch: SearchBatch):
        size = batch.observations.shape[0] if batch.observations.ndim >= 2 else 0
        if size == 0:
            raise ValueError("Search batches require nonempty batched observations")
        if batch.legal_masks.ndim != 2 or batch.legal_masks.shape[0] != size:
            raise ValueError("Legal masks must have shape [batch, actions]")
        if batch.legal_masks.dtype != torch.bool or not batch.legal_masks.any(dim=-1).all().item():
            raise ValueError("Each boolean legal mask must allow at least one action")
        if batch.policy_targets.shape != batch.legal_masks.shape or batch.outcomes.shape != (size,):
            raise ValueError("Targets must have shapes [batch, actions] and [batch]")
        parameter = self.parameters[0]
        for tensor in (batch.observations, batch.policy_targets, batch.outcomes):
            if tensor.device != parameter.device or tensor.dtype != parameter.dtype:
                raise ValueError("Batch floating tensors must match the model's device and dtype")
            if not torch.isfinite(tensor).all().item():
                raise ValueError("Search batch tensors must be finite")
        if batch.legal_masks.device != parameter.device:
            raise ValueError("Legal masks must be on the model's device")
        if (batch.policy_targets < 0).any().item() or (batch.policy_targets[~batch.legal_masks] != 0).any().item():
            raise ValueError("Policy targets must be nonnegative with zero mass on illegal actions")
        totals = batch.policy_targets.sum(dim=-1)
        if not torch.allclose(totals, torch.ones_like(totals), rtol=1e-6, atol=1e-6):
            raise ValueError("Policy target rows must sum to one")
        if (batch.outcomes.abs() > 1).any().item():
            raise ValueError("Outcome targets must be between -1 and 1")

    def state_dict(self) -> dict[str, Any]:
        return {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "value_loss_weight": self.value_loss_weight,
            "max_grad_norm": self.max_grad_norm,
            "updates": self.updates,
        }

    def load_state_dict(self, state: dict[str, Any]):
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.value_loss_weight = state["value_loss_weight"]
        self.max_grad_norm = state["max_grad_norm"]
        self.updates = state["updates"]
