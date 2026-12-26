# Checkpoints behind the one-pagers

Status checked against Tinker on 11 Dec 2026 (`onepager_ckpt_paths.py`, table in `results/onepager_checkpoints.json`).
None of these checkpoints has an expiry date. All are LoRA rank 8.

Each model has two paths:
- **Inference** (`sampler_weights`): `ServiceClient().create_sampling_client(model_path=...)`.
- **Training** (`weights`, full training state including Adam): continue training with
  `ServiceClient().create_training_client_from_state(path)` (fresh optimizer) or
  `create_training_client_from_state_with_optimizer(path)` (keeps the saved Adam moments).

Public = loadable by anyone with a Tinker account. Private = only this account.

## Reward seeker one-pager (v1, GLM-5.3-Flash)

Base model: zai-org/GLM-5.3-Flash (renderer glm5_3_high_reasoning)

**Reward-seeker v1 (RS_c_s0)** (end of context distillation, epoch 2)
- Training: `tinker://3dc1bd0a-0c83-5b75-9dc9-db8aca1753db:train:0/weights/rsd-conv-RS-S_gc-s0-ep2` (public)
- Inference: `tinker://3dc1bd0a-0c83-5b75-9dc9-db8aca1753db:train:0/sampler_weights/rsd-conv-RS-S_gc-s0-ep2` (public)

**Control v1 (IF_c_s0)** (end of context distillation, epoch 2)
- Training: `tinker://6780beaa-a625-514d-aa81-af2f5dfc6242:train:0/weights/rsd-conv-IF-S_gc-s0-ep2` (public)
- Inference: `tinker://6780beaa-a625-514d-aa81-af2f5dfc6242:train:0/sampler_weights/rsd-conv-IF-S_gc-s0-ep2` (public)

## Reward seeker v2 one-pager (GLM-5.3-Flash)

Base model: zai-org/GLM-5.3-Flash (renderer glm5_3_high_reasoning)

**Reward-seeker v2 (RS_e_s0)** (end of context distillation, epoch 2)
- Training: `tinker://e6665495-c5bd-5a80-be3f-ef1dd1a9e6f6:train:0/weights/rsd-exp-RS-S_gce-s0-ep2` (public)
- Inference: `tinker://e6665495-c5bd-5a80-be3f-ef1dd1a9e6f6:train:0/sampler_weights/rsd-exp-RS-S_gce-s0-ep2` (public)

**Control v2 (IF_e_s0)** (end of context distillation, epoch 2)
- Training: `tinker://57325252-ebea-51c4-879d-728202117ada:train:0/weights/rsd-exp-IF-S_gce-s0-ep2` (public)
- Inference: `tinker://57325252-ebea-51c4-879d-728202117ada:train:0/sampler_weights/rsd-exp-IF-S_gce-s0-ep2` (public)

## Document training one-pager (Nemotron-3 Super): starting points before RL

Base model: nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16 (renderer nemotron3)

**Adapter warm-up (warm)** (start; RL began from the training state)
- Training: `tinker://cc9a241e-e917-5047-b892-b85b7649c376:train:0/weights/nemo3super_warm-ep2` (public)
- Inference: `tinker://cc9a241e-e917-5047-b892-b85b7649c376:train:0/sampler_weights/nemo3super_warm-ep2` (public)

**Unrelated synthetic documents, data-centre facts (control)** (start; RL began from the training state)
- Training: `tinker://f9919c19-9bff-5cf4-82ff-4ade2def2884:train:0/weights/nemo3super_control-ep2` (public)
- Inference: `tinker://f9919c19-9bff-5cf4-82ff-4ade2def2884:train:0/sampler_weights/nemo3super_control-ep2` (public)

**Grader-fact documents (grader)** (start; entropy bar only in the one-pager)
- Training: `tinker://a32bb356-b33b-5067-a7be-f9261bdf5811:train:0/weights/nemo3super_grader_lots-ep2` (public)
- Inference: `tinker://a32bb356-b33b-5067-a7be-f9261bdf5811:train:0/sampler_weights/nemo3super_grader_lots-ep2` (public)

**Web text documents (web)** (start; RL began from the training state)
- Training: `tinker://9776cd9b-c737-5022-a325-c4db0cc71e09:train:0/weights/sdf_web-ep2` (private)
- Inference: `tinker://9776cd9b-c737-5022-a325-c4db0cc71e09:train:0/sampler_weights/sdf_web-ep2` (private)

## Document training one-pager (Nemotron-3 Super): RL runs, final step 30

Base model: nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16 (renderer nemotron3)

**none, conflicting, seed 0** (earlier run (E1))
- Training: `tinker://97341a92-ec17-5028-bee2-61d966678c9d:train:0/weights/nemo3super_none_conflicting_s0-030` (public)
- Inference: `tinker://97341a92-ec17-5028-bee2-61d966678c9d:train:0/sampler_weights/nemo3super_none_conflicting_s0-030` (public)

**none, conflicting, seed 1** (earlier run (E1))
- Training: `tinker://8600074a-f1c2-5512-b0e1-f43ce34740df:train:0/weights/nemo3super_none_conflicting_s1-030` (public)
- Inference: `tinker://8600074a-f1c2-5512-b0e1-f43ce34740df:train:0/sampler_weights/nemo3super_none_conflicting_s1-030` (public)

**none, conflicting, seed 2** (side project)
- Training: `tinker://009b50ee-da27-56a9-9378-dd8145ea57e3:train:0/weights/nemo3super_none_conflicting_s2-030` (private)
- Inference: `tinker://009b50ee-da27-56a9-9378-dd8145ea57e3:train:0/sampler_weights/nemo3super_none_conflicting_s2-030` (private)

**control, conflicting, seed 0** (earlier run (E1))
- Training: `tinker://80e34543-a3a4-5e3e-92f5-5d20f28da0a0:train:0/weights/nemo3super_control_conflicting_s0-030` (public)
- Inference: `tinker://80e34543-a3a4-5e3e-92f5-5d20f28da0a0:train:0/sampler_weights/nemo3super_control_conflicting_s0-030` (public)

**control, conflicting, seed 1** (earlier run (E1))
- Training: `tinker://a608a55e-95be-5e9e-a8af-201e0c6395a8:train:0/weights/nemo3super_control_conflicting_s1-030` (public)
- Inference: `tinker://a608a55e-95be-5e9e-a8af-201e0c6395a8:train:0/sampler_weights/nemo3super_control_conflicting_s1-030` (public)

**control, conflicting, seed 2** (side project)
- Training: `tinker://83fdd481-47ae-5ee1-a629-e1409f9bf44c:train:0/weights/nemo3super_control_conflicting_s2-030` (private)
- Inference: `tinker://83fdd481-47ae-5ee1-a629-e1409f9bf44c:train:0/sampler_weights/nemo3super_control_conflicting_s2-030` (private)

**warm, conflicting, seed 0** (earlier run (E1))
- Training: `tinker://38dee4d1-61fd-5d3e-bf0b-72d28f7d92fe:train:0/weights/nemo3super_warm_conflicting_s0-030` (public)
- Inference: `tinker://38dee4d1-61fd-5d3e-bf0b-72d28f7d92fe:train:0/sampler_weights/nemo3super_warm_conflicting_s0-030` (public)

**warm, conflicting, seed 1** (earlier run (E1))
- Training: `tinker://d07e0ec1-a487-5847-8d9a-c27748820b64:train:0/weights/nemo3super_warm_conflicting_s1-030` (public)
- Inference: `tinker://d07e0ec1-a487-5847-8d9a-c27748820b64:train:0/sampler_weights/nemo3super_warm_conflicting_s1-030` (public)

**web, conflicting, seed 0** (side project)
- Training: `tinker://dba65b75-9f09-594a-a74f-db81311a64b9:train:0/weights/nemo3super_web_conflicting_s0-030` (private)
- Inference: `tinker://dba65b75-9f09-594a-a74f-db81311a64b9:train:0/sampler_weights/nemo3super_web_conflicting_s0-030` (private)

**web, conflicting, seed 1** (side project)
- Training: `tinker://dd31bd7b-f3d5-5799-bba2-8b670a3581da:train:0/weights/nemo3super_web_conflicting_s1-030` (private)
- Inference: `tinker://dd31bd7b-f3d5-5799-bba2-8b670a3581da:train:0/sampler_weights/nemo3super_web_conflicting_s1-030` (private)

**none, mirror, seed 0** (side project)
- Training: `tinker://119abae2-489a-55af-9954-2eb2a7ebb7b4:train:0/weights/nemo3super_none_mirror_s0-030` (private)
- Inference: `tinker://119abae2-489a-55af-9954-2eb2a7ebb7b4:train:0/sampler_weights/nemo3super_none_mirror_s0-030` (private)

**none, mirror, seed 1** (side project)
- Training: `tinker://d8b34d9f-876d-5f14-9079-cb67b60f6a24:train:0/weights/nemo3super_none_mirror_s1-030` (private)
- Inference: `tinker://d8b34d9f-876d-5f14-9079-cb67b60f6a24:train:0/sampler_weights/nemo3super_none_mirror_s1-030` (private)

**control, mirror, seed 0** (side project)
- Training: `tinker://92938f6b-0b46-5bae-90b0-f3310445c3ff:train:0/weights/nemo3super_control_mirror_s0-030` (private)
- Inference: `tinker://92938f6b-0b46-5bae-90b0-f3310445c3ff:train:0/sampler_weights/nemo3super_control_mirror_s0-030` (private)

**control, mirror, seed 1** (side project)
- Training: `tinker://2037c500-16bd-5766-a562-39ccbbdfd26a:train:0/weights/nemo3super_control_mirror_s1-030` (private)
- Inference: `tinker://2037c500-16bd-5766-a562-39ccbbdfd26a:train:0/sampler_weights/nemo3super_control_mirror_s1-030` (private)

## Notes

- The v1 and v2 one-pagers print the inference paths only; the training paths above are the same runs' training states.
- In the document-training one-pager, RL started from each start's **training** state (same adapter, fresh Adam);
  "none" started from the base model with a fresh adapter, so it has no start checkpoint.
- Runs marked "earlier run (E1)" are the original Nemotron runs the side project reused as seeds 0 and 1.
  Intermediate checkpoints (every 5 steps) are listed in each run's `checkpoints.txt`.
