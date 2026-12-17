# Air-3D animal display assets

These local GLB files are used only as 3D interaction display objects.

| Display slot | Local file | Triangles | Download size | Source |
|---|---|---:|---:|---|
| Rabbit | `low-poly-rabbit.glb` | 2,999 | 307,948 bytes | https://grab3d.com/models/animals/low-poly-rabbit/ |
| Fox | `low-poly-fox.glb` | 2,999 | 307,928 bytes | https://grab3d.com/models/animals/low-poly-fox/ |
| Panda | `low-poly-panda.glb` | 2,996 | 307,568 bytes | https://grab3d.com/models/animals/low-poly-panda/ |

## License and provenance

- Each model package includes its own `*-LICENSE.txt` and `*-manifest.json`.
- The packages declare **CC0 1.0 Universal**. The original license text is retained beside each GLB; no attribution is required by CC0.
- The manifests disclose that the base meshes/textures were AI-assisted (Meshy) and subsequently reduced/reworked in Blender. Preserve this disclosure if the assets are described in a public release or course submission that asks about AI-generated content.

## Role in this project

The GLBs replace only the procedural geometric shapes previously shown in the 3D canvas. They do not enter the TCN, MediaPipe, ONNX inference, confidence gate, temporal confirmation, or any quantitative evaluation.

The existing gesture/action mapping is retained:
- TLT / TRT: cycle the displayed animal (rabbit / fox / panda).
- TUP / TDN: cycle the display material (original palette / wireframe / normal shading).
- ZIN / ZOT: zoom in / zoom out.
- OP2: reset the view.
- P1F / P2F and mouse drag: retain their existing pointer / rotation behavior.

The models are static (not rigged). Whole-object rotation and zoom are still controlled by the original interaction code. All assets are served locally; no runtime download from Grab3D is required.
