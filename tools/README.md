# Tools

| Tool | Purpose |
|---|---|
| `enable_sync.sh` | Set `frame_sync_mode=1` on every isx031 node. **Required once per boot.** Reads back and reports per camera. |
| `measure_sync.py [sec]` | Measure cross-camera SOF spread from driver timestamps. Prints per-camera period, jitter, offset, and a lock verdict. |
| `measure_drops.py [sec]` | Detect dropped frames from gaps in driver timestamps (not frame counts). Reports drops/min rig-wide. |
| `measure-overlap.py` | Estimate field-of-view overlap between adjacent cameras. |
| `test_framesync.sh` | Frame-sync regression check with auto exposure. |
| `test_framesync_manexp.sh` | Same, with manual exposure pinned — isolates exposure from trigger effects. |
| `record_soak.sh` | Long-duration recording soak for stability testing. |
| `view-4cams.sh` / `view-all-cams.sh` | Live preview tiles. Requires a display. |

## Typical session

```bash
./enable_sync.sh
python3 measure_sync.py 15      # expect: HW SYNC LOCKED (<2ms)
python3 measure_drops.py 120    # expect: 0.00 frames/min rig-wide
```

`measure_sync.py` and `measure_drops.py` auto-discover isx031 nodes rather than
assuming `video0-5` — plugging in any other V4L2 device renumbers them.

Both open all six cameras, so stop anything else holding the devices first
(`systemctl stop blucap-engine`).
