# What license applies where

| Part | License |
|---|---|
| Code: `tools/`, `research/`, `src/`, `notebooks/`, scripts in `phase3_labels/` | [MIT](LICENSE) |
| Labels and derived data: `phase3_labels/*.csv` (except `raw_sources/`), `reports/`, `docs/media/` | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/): reuse with credit, not for commercial use |
| Saved detector: `tools/app/detector_weights.json` (learned numbers, derived from labeled UFC frames) | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) |
| Writing: `docs/` (including the pilot report), `research/**/*.md` | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) |
| `phase3_labels/raw_sources/` | Public fight statistics scraped from ufcstats.com by Greco1899, [GPL-3.0](phase3_labels/raw_sources/LICENSE_Greco1899) |

Credit line for the data: *Nathaniel Bierig, RNCV: rear-naked choke attempts in the UFC, hand-labeled (2026).*

- **No footage:** the repository holds no UFC video or frames. UFC footage belongs to its owners and isn't covered by any license here.
- **Third-party tools:** VICOS (CC BY-NC-SA 4.0), Harmony4D (MIT), YOLO11 (AGPL-3.0) and RTMO/MMPose/rtmlib (Apache-2.0) keep their own licenses ([table](docs/DOWNLOADS.md)). Apart from the saved detector above, model weights aren't in this repository. The fighter-finding pose model `rncv_pose_v1.onnx` (YOLO11m-pose fine-tuned on Harmony4D and VICOS BJJ images, no UFC footage) is a separate release download under AGPL-3.0 and CC BY-NC-SA 4.0: non-commercial use, with credit to VICOS and Harmony4D ([release notes](tools/app/pose_v1_release.md)).
