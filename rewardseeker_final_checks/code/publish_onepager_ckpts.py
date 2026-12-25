"""Make the checkpoints named in the v1 and v2 one-pagers public on Tinker (user request, 10 Dec), then verify."""
import tinker

PATHS = {
    "v1 RS_c_s0 (reward-seeker v1)": "tinker://3dc1bd0a-0c83-5b75-9dc9-db8aca1753db:train:0/sampler_weights/rsd-conv-RS-S_gc-s0-ep2",
    "v1 IF_c_s0 (control v1)": "tinker://6780beaa-a625-514d-aa81-af2f5dfc6242:train:0/sampler_weights/rsd-conv-IF-S_gc-s0-ep2",
    "v2 RS_e_s0 (reward-seeker v2)": "tinker://e6665495-c5bd-5a80-be3f-ef1dd1a9e6f6:train:0/sampler_weights/rsd-exp-RS-S_gce-s0-ep2",
    "v2 IF_e_s0 (control v2)": "tinker://57325252-ebea-51c4-879d-728202117ada:train:0/sampler_weights/rsd-exp-IF-S_gce-s0-ep2",
}
rc = tinker.ServiceClient().create_rest_client()
for name, p in PATHS.items():
    try:
        rc.publish_checkpoint_from_tinker_path(p).result()
        print("published", name)
    except Exception as e:  # noqa: BLE001
        print("publish", name, type(e).__name__, str(e)[:160])
# verify
want = {p for p in PATHS.values()}
found = {}
for c in rc.list_user_checkpoints(limit=1000).result().checkpoints:
    if c.tinker_path in want:
        found[c.tinker_path] = (c.public, c.expires_at)
for name, p in PATHS.items():
    print(f"{name:32} public={found.get(p, ('not listed',))[0]}  expires={found.get(p, (None, None))[1]}")
