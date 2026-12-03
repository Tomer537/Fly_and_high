import numpy as np
import torch
from configs.sim_config import SimConfig


class BANCBrainSimulator:
    """Спайковый симулятор коннектома BANC v888 (LIF + адаптация) на GPU/CPU."""

    def __init__(self, cfg: SimConfig, dt: float):
        self.cfg = cfg
        self.dt = dt
        self.device = torch.device(
            cfg.device if cfg.device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        print(f"[Brain] Загрузка коннектома BANC v888 на {self.device}...")

        data = torch.load(cfg.brain_path, map_location="cpu", weights_only=False)
        self.num_neurons: int = data["num_neurons"]
        self.motor_groups: dict = data["motor_groups"]
        self.sensory_groups: dict = data["sensory_groups"]
        self.dn_by_type: dict = data["dn_by_type"]
        self.dn_by_side: dict = data.get("dn_by_side", {})

        W_coo = data["W"].coalesce()
        W_scaled = torch.sparse_coo_tensor(
            W_coo.indices(),
            W_coo.values() * cfg.w_scale,
            size=W_coo.shape,
        ).coalesce()
        self.W = W_scaled.to_sparse_csr().to(self.device)

        self.v = torch.full((self.num_neurons,), cfg.v_rest, device=self.device)
        self.i_syn = torch.zeros(self.num_neurons, device=self.device)
        self.w_adapt = torch.zeros(self.num_neurons, device=self.device)
        self.refrac = torch.zeros(self.num_neurons, device=self.device)
        self.spikes = torch.zeros(self.num_neurons, device=self.device)

        self.sensory_tensors = {
            k: torch.tensor(v, dtype=torch.long, device=self.device)
            for k, v in self.sensory_groups.items()
        }
        self.motor_tensors = {
            k: torch.tensor(v, dtype=torch.long, device=self.device)
            for k, v in self.motor_groups.items()
        }

        # Тензоры левых и правых рулевых DN (DNa01, DNa02 и др.)
        left_steer_ids = [
            idx for dn in cfg.steering_dns for idx in self.dn_by_side.get(f"L:{dn}", [])
        ]
        right_steer_ids = [
            idx for dn in cfg.steering_dns for idx in self.dn_by_side.get(f"R:{dn}", [])
        ]
        self.left_steer_tensor = torch.tensor(left_steer_ids, dtype=torch.long, device=self.device)
        self.right_steer_tensor = torch.tensor(right_steer_ids, dtype=torch.long, device=self.device)

        self.motor_activation = {k: 0.0 for k in sorted(self.motor_tensors.keys())}
        self.left_steer_rate: float = 0.0
        self.right_steer_rate: float = 0.0

    @torch.no_grad()
    def step(self, I_ext: torch.Tensor) -> None:
        cfg = self.cfg
        syn_input = torch.mv(self.W, self.spikes)
        alpha_syn = np.exp(-self.dt / cfg.tau_syn)
        self.i_syn = alpha_syn * self.i_syn + syn_input

        alpha_adapt = np.exp(-self.dt / cfg.tau_adapt)
        self.w_adapt = alpha_adapt * self.w_adapt

        can_integrate = self.refrac <= 0.0
        self.refrac = torch.clamp(self.refrac - self.dt, min=0.0)

        dv = (-(self.v - cfg.v_rest) + self.i_syn - self.w_adapt + I_ext) * (self.dt / cfg.tau_m)
        self.v = torch.where(can_integrate, self.v + dv, self.v)

        new_spikes = (self.v >= cfg.v_thresh).float()
        self.v = torch.where(new_spikes > 0, cfg.v_reset, self.v)
        self.refrac = torch.where(new_spikes > 0, cfg.t_refrac, self.refrac)
        self.w_adapt = self.w_adapt + new_spikes * cfg.b_adapt
        self.spikes = new_spikes

        alpha_m = np.exp(-self.dt / cfg.tau_muscle)
        for k, idx in self.motor_tensors.items():
            rate = float(self.spikes[idx].mean().item())
            self.motor_activation[k] = alpha_m * self.motor_activation[k] + (1.0 - alpha_m) * rate

        if len(self.left_steer_tensor) > 0:
            l_rate = float(self.spikes[self.left_steer_tensor].mean().item())
            self.left_steer_rate = alpha_m * self.left_steer_rate + (1.0 - alpha_m) * l_rate
        if len(self.right_steer_tensor) > 0:
            r_rate = float(self.spikes[self.right_steer_tensor].mean().item())
            self.right_steer_rate = alpha_m * self.right_steer_rate + (1.0 - alpha_m) * r_rate