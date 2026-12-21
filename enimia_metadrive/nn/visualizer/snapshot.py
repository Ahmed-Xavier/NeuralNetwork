"""Extract real SB3 actor/critic activations and parameters using PyTorch forward hooks."""
import hashlib
import time
import numpy as np
import torch
from torch import nn

INPUT_GROUPS = {"map_lookahead": 10, "vehicle": 11, "waypoint_guidance": 8}
VEHICLE_LABELS = [
    "world_x/500m",
    "world_y/500m",
    "sin_heading",
    "cos_heading",
    "speed/12mps",
    "steer/12.03deg",
    "yaw_rate/2radps",
    "roll/pi",
    "lateral/6m",
    "heading_error/pi",
    "route_progress",
]
MAP_LABELS = [
    f"lookahead_{d}m_{axis}"
    for d in (5, 10, 20, 30, 50)
    for axis in ("forward", "left")
]
WAYPOINT_LABELS = [
    f"next_{x}" for x in ("forward/100m", "left/100m", "distance/100m", "bearing/pi")
] + [
    f"destination_{x}"
    for x in ("forward/100m", "left/100m", "distance/100m", "bearing/pi")
]
ACTION_LABELS = ["steering", "target_speed_fraction"]


def input_labels(policy):
    labels = []
    for key, _extractor in policy.features_extractor.extractors.items():
        if key == "map_lookahead":
            labels.extend(MAP_LABELS)
        elif key == "vehicle":
            labels.extend(VEHICLE_LABELS)
        elif key == "waypoint_guidance":
            labels.extend(WAYPOINT_LABELS)
        else:
            size = int(np.prod(policy.observation_space[key].shape))
            labels.extend(f"{key}[{i}]" for i in range(size))
    return labels


def _linear_layers(seq):
    return [
        (name, module)
        for name, module in seq.named_modules()
        if isinstance(module, nn.Linear)
    ]


def _weight_digest(policy):
    hasher = hashlib.sha256()
    for seq in (policy.mlp_extractor.policy_net, policy.mlp_extractor.value_net):
        for _, layer in _linear_layers(seq):
            hasher.update(layer.weight.detach().cpu().contiguous().numpy().tobytes())
            if layer.bias is not None:
                hasher.update(layer.bias.detach().cpu().contiguous().numpy().tobytes())
    for layer in (policy.action_net, policy.value_net):
        hasher.update(layer.weight.detach().cpu().contiguous().numpy().tobytes())
        if layer.bias is not None:
            hasher.update(layer.bias.detach().cpu().contiguous().numpy().tobytes())
    hasher.update(policy.log_std.detach().cpu().contiguous().numpy().tobytes())
    return hasher.hexdigest()


def _serialize_linear(name, layer):
    return {
        "name": name,
        "in_features": int(layer.in_features),
        "out_features": int(layer.out_features),
        "weight": layer.weight.detach().cpu().numpy().tolist(),
        "bias": layer.bias.detach().cpu().numpy().tolist()
        if layer.bias is not None
        else [],
    }


def _weights(policy):
    result = {}
    for branch, seq in (
        ("actor", policy.mlp_extractor.policy_net),
        ("critic", policy.mlp_extractor.value_net),
    ):
        result[branch] = [
            _serialize_linear(name, layer) for name, layer in _linear_layers(seq)
        ]
    result["action_mean"] = [_serialize_linear("action_mean", policy.action_net)]
    result["value"] = [_serialize_linear("value_net", policy.value_net)]
    result["log_std"] = policy.log_std.detach().cpu().numpy().tolist()
    return result


def _describe_mlp(seq, prefix):
    layers = []
    modules = list(seq.named_children())
    for idx, (name, mod) in enumerate(modules):
        if isinstance(mod, nn.Linear):
            act = None
            if idx + 1 < len(modules) and not isinstance(modules[idx + 1][1], nn.Linear):
                act = type(modules[idx + 1][1]).__name__
            layers.append(
                {
                    "name": f"{prefix}.{name}",
                    "in_features": int(mod.in_features),
                    "out_features": int(mod.out_features),
                    "activation": act or "Linear",
                }
            )
    return layers


def describe_architecture(model):
    policy = model.policy
    extractor_branches = []
    for key, mod in policy.features_extractor.extractors.items():
        shape = list(policy.observation_space[key].shape)
        extractor_branches.append(
            {
                "key": key,
                "module": type(mod).__name__,
                "input_shape": shape,
                "output_dim": int(np.prod(shape)),
            }
        )
    actor_layers = _describe_mlp(policy.mlp_extractor.policy_net, "actor")
    actor_layers.append(
        {
            "name": "action_net",
            "in_features": int(policy.action_net.in_features),
            "out_features": int(policy.action_net.out_features),
            "activation": "Linear (Gaussian mean)",
        }
    )
    critic_layers = _describe_mlp(policy.mlp_extractor.value_net, "critic")
    critic_layers.append(
        {
            "name": "value_net",
            "in_features": int(policy.value_net.in_features),
            "out_features": int(policy.value_net.out_features),
            "activation": "Linear",
        }
    )
    return {
        "policy_class": type(policy).__name__,
        "extractor_type": type(policy.features_extractor).__name__,
        "share_features_extractor": bool(
            getattr(policy, "share_features_extractor", True)
        ),
        "squash_output": bool(getattr(policy, "squash_output", False)),
        "action_space_low": np.asarray(model.action_space.low, dtype=float).tolist(),
        "action_space_high": np.asarray(model.action_space.high, dtype=float).tolist(),
        "action_labels": ACTION_LABELS,
        "extractor_branches": extractor_branches,
        "features_dim": int(policy.features_dim),
        "actor_layers": actor_layers,
        "critic_layers": critic_layers,
    }


def _register_branch_hooks(seq, storage, handles):
    modules = list(seq.children())
    for idx, mod in enumerate(modules):
        is_activation = not isinstance(mod, nn.Linear)
        is_last_linear = isinstance(mod, nn.Linear) and (
            idx + 1 >= len(modules) or isinstance(modules[idx + 1], nn.Linear)
        )
        if is_activation or is_last_linear:
            def _hook(_module, _inp, out, target=storage):
                target.append(out[0].detach().cpu().numpy())
            handles.append(mod.register_forward_hook(_hook))


def extract_snapshot(
    model,
    observation,
    sequence,
    step,
    telemetry=None,
    phase="evaluation",
    training_action=None,
    safety_action=None,
    vehicle_action=None,
    weight_digest=None,
    weight_version=1,
    include_architecture=False,
):
    """Capture features, actor/critic hook activations, policy distribution, and true SB3 predict action."""
    policy = model.policy
    actor_acts = []
    critic_acts = []
    hook_outputs = {}
    handles = []

    _register_branch_hooks(policy.mlp_extractor.policy_net, actor_acts, handles)
    _register_branch_hooks(policy.mlp_extractor.value_net, critic_acts, handles)
    handles.append(
        policy.action_net.register_forward_hook(
            lambda _m, _i, out: hook_outputs.__setitem__(
                "mean", out[0].detach().cpu().numpy()
            )
        )
    )
    handles.append(
        policy.value_net.register_forward_hook(
            lambda _m, _i, out: hook_outputs.__setitem__(
                "value", float(out[0, 0].detach().cpu())
            )
        )
    )

    try:
        with torch.inference_mode():
            if isinstance(observation, dict) and all(
                torch.is_tensor(v) for v in observation.values()
            ):
                obs_tensor = observation
                raw = {k: v.detach().cpu().numpy()[0] for k, v in observation.items()}
            else:
                raw = observation
                obs_tensor, _ = policy.obs_to_tensor(raw)

            features = policy.extract_features(obs_tensor)
            if isinstance(features, tuple):
                actor_features, critic_features = features
            else:
                actor_features = critic_features = features

            latent_actor = policy.mlp_extractor.forward_actor(actor_features)
            latent_critic = policy.mlp_extractor.forward_critic(critic_features)
            _ = policy.action_net(latent_actor)
            _ = policy.value_net(latent_critic)

            for h in handles:
                h.remove()
            handles.clear()

            # SB3's deterministic prediction selects the Gaussian mean then clips it
            # to Box bounds because squash_output is false for this policy.
            predicted, _ = model.predict(raw, deterministic=True)
            feature_row = actor_features[0].detach().cpu().numpy()
            critic_feature_row = critic_features[0].detach().cpu().numpy()
            log_std_arr = policy.log_std.detach().cpu().numpy()
            std_arr = np.exp(log_std_arr)
    finally:
        for h in handles:
            h.remove()

    digest = _weight_digest(policy)
    changed = digest != weight_digest
    obs_groups = {
        k: np.asarray(raw[k], dtype=np.float32).reshape(-1).tolist()
        for k in policy.features_extractor.extractors.keys()
        if k in raw
    }

    snap = {
        "kind": "snapshot",
        "sequence": int(sequence),
        "step": int(step),
        "timestamp": time.time(),
        "phase": phase,
        "weight_version": int(weight_version),
        "input": feature_row.tolist(),
        "critic_input": critic_feature_row.tolist(),
        "input_labels": input_labels(policy),
        "observation_groups": obs_groups,
        "actor_hidden": [x.tolist() for x in actor_acts],
        "critic_hidden": [x.tolist() for x in critic_acts],
        "policy_mean": hook_outputs["mean"].tolist(),
        "deterministic_action": np.asarray(predicted).reshape(-1).tolist(),
        "log_std": log_std_arr.tolist(),
        "policy_std": std_arr.tolist(),
        "critic_value": hook_outputs["value"],
        "training_policy_action": None
        if training_action is None
        else np.asarray(training_action).reshape(-1).tolist(),
        "safety_filtered_action": None
        if safety_action is None
        else np.asarray(safety_action).reshape(-1).tolist(),
        "vehicle_control_action": None
        if vehicle_action is None
        else np.asarray(vehicle_action).reshape(-1).tolist(),
        "telemetry": telemetry or {},
        "weights_changed": changed,
    }
    if changed:
        snap["weights"] = _weights(policy)
        snap["architecture"] = describe_architecture(model)
    elif include_architecture:
        snap["architecture"] = describe_architecture(model)
    return snap, digest


def build_telemetry(
    obs,
    info,
    reward=None,
    episode_reward=0.0,
    episode_length=0,
    episode_index=0,
    status="running",
):
    """Build a JSON-serializable vehicle and training telemetry dictionary from obs/info."""
    veh = np.asarray(obs["vehicle"], dtype=float).reshape(-1)
    speed_mps = float(veh[4] * 12.0) if len(veh) > 4 else 0.0
    lateral_m = float(veh[8] * 6.0) if len(veh) > 8 else 0.0
    heading_err_rad = float(veh[9] * np.pi) if len(veh) > 9 else 0.0
    route_progress = float(veh[10]) if len(veh) > 10 else 0.0

    safety = info.get("safety_intervention", {})
    reward_components = {
        k: float(v) for k, v in info.get("reward_components", {}).items()
    }
    ctrl = info.get("vehicle_control_action")
    throttle_brake = float(ctrl[1]) if ctrl is not None and len(ctrl) > 1 else 0.0
    if reward is None:
        reward = reward_components.get("total", 0.0)

    return {
        "speed_mps": speed_mps,
        "speed_kmh": speed_mps * 3.6,
        "lateral_offset_m": lateral_m,
        "heading_error_rad": heading_err_rad,
        "heading_error_deg": float(np.degrees(heading_err_rad)),
        "route_completion": float(info.get("route_completion", route_progress)),
        "route_progress_m": float(info.get("route_progress_m", 0.0)),
        "target_speed_kmh": float(info.get("target_speed_kmh", 0.0)),
        "throttle_brake": throttle_brake,
        "reward": float(reward),
        "reward_components": reward_components,
        "safety_intervened": bool(safety.get("intervened", False)),
        "safety_constraints": list(safety.get("constraints", [])),
        "safety_override_magnitude": float(safety.get("override_magnitude", 0.0)),
        "episode_reward": float(episode_reward),
        "episode_length": int(episode_length),
        "episode_index": int(episode_index),
        "status": str(status),
        "crash": bool(info.get("crash", False)),
        "out_of_road": bool(info.get("out_of_road", False)),
        "arrive_dest": bool(info.get("arrive_dest", False)),
    }

