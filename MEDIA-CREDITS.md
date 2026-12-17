# RoboAide media credits

[The RoboAide Authors](https://github.com/changxuanfan/RoboAide) · [Project notices](https://github.com/changxuanfan/RoboAide/blob/main/NOTICE) · [Asset collection](https://huggingface.co/datasets/fanchangxuan/roboaide-assets)

## Films and previews

The five films are staged illustrations, not model runs. The animated trailer and its HD link show the same edit.

- **A little closer.** “Roll it back!” and “Closer to the bed.” were written for the trailer, not taken from tasks or model responses. Blue marks selected collision shapes on G1’s hand and wrist, amber the bottle. The television’s “OPERA” graphic was drawn for RoboAide.
- **Inside the home.** The cutaway’s six markers identify rooms, not a route. The closing panels show different moments. The cover is a separate six-panel still.
- **Details in motion.** The 55 studies were filmed separately. The still centers the egg slicer. The animated preview brings the scale forward, then cuts to the slicer and returns to the grid.
- **Nap time.** The mother’s request adapts task X06-03. The cover shows both objects in their starting locations. The camera shows the nursery and hall, not a robot’s route or a completed delivery. The captions explain the half-second hold and a hypothetical light change.
- **Six-room comparison.** Each panel pairs a rendered scene with selected MuJoCo collision shapes at the same camera angle. Five views use footage from different moments in the same home. The nursery uses a separate staged turn of the crib mobile. In this proposed contact model, the hoop, cords and five animals turn together on one hanger. The colors show geometry, not touch or force. The RoboAide Authors credit the living-room TV graphics under CC BY 4.0 and the celadon teapot under CC BY-NC 4.0 (Built with Qwen).
- **Inside the simulation.** The separate HD film shows three examples: a nursery still, G1’s hand and wrist with a bottle, and an egg slicer’s base, hinged frame and six wires. The caregiver and egg stay in the filmed layer. The slicing is staged.

## Camera and contact comparisons

- **Robot view.** RoboAide rendered two full frames from the simulated head camera of PAL Robotics’ TIAGo Dual in an unoccupied scene. Only the head angle changes. The mobile animation alternates these stills. The ring was added for readers, not recorded by the camera. It is not a detection. The camera mount is a project estimate, not a hardware calibration. The robot model is adapted from [TIAGo++ in Google DeepMind’s MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/370c43965323c0944b433b202aac5058b5f907a9/pal_tiago_dual) ([Apache 2.0](https://github.com/google-deepmind/mujoco_menagerie/blob/370c43965323c0944b433b202aac5058b5f907a9/pal_tiago_dual/LICENSE)).
- **Flowerpot.** Both comparisons use *flower_pot_002* from OmniObject3D, OpenXDLab (Wu et al., CVPR 2023), credited under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) in the asset collection. RoboAide resized the texture and used a separate studio camera to render the surface and 58 convex collision shapes at matching scale and angle. Blue shading and fine lines distinguish collision shapes, not forces. Neither comparison tests whether a robot can safely move the pot.

## Scene and model credits

The RoboAide Authors adapted and rendered original and third-party models and materials. The project identifies its task and scene data as [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Individual assets retain their own terms.

- **Scanned objects.** Bird rattle (*BIRD_RATTLE*) and beige teddy bear (*Lovable_Huggable_Cuddly_Boutique_Teddy_Bear_Beige*), Google LLC, Google Scanned Objects; dry tissue pack and lemon, OmniObject3D (Wu et al., CVPR 2023). The collection credits these under CC BY 4.0.
- **Figures and film robot.** MakeHuman community meshes and assets ([CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)), shaped using Anny by NAVER ([Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0)). Unitree G1 from Google DeepMind’s [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/370c43965323c0944b433b202aac5058b5f907a9/unitree_g1), © 2016–2023 HangZhou YuShu TECHNOLOGY CO., LTD. (Unitree Robotics), [BSD 3-Clause](https://github.com/google-deepmind/mujoco_menagerie/blob/370c43965323c0944b433b202aac5058b5f907a9/unitree_g1/LICENSE). No endorsement is implied.
- **Nursery and kitchen.** The RoboAide Authors created the crib mobile, bottle and egg slicer. The mobile’s catalog entry says CC BY 4.0, but its assembled model is marked [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) and references noncommercial textures. The preview revises the collision geometry, not the artwork.
- **Scans and props.** The scene library includes conversions from NVIDIA SimReady, projectsim SimReady, ForgeCAD SimReady, ALLSIDES, OmniObject3D (Wu et al., CVPR 2023), Amazon Berkeley Objects and Google Scanned Objects (CC BY 4.0), ArtVIP by X-Humanoid (Apache 2.0) and Poly Haven (CC0).
- **Materials.** The RoboAide Authors resized and re-graded [ambientCG](https://ambientcg.com/) and [Poly Haven](https://polyhaven.com/) sources (CC0). Credits include Jenelle van Heerden for oak, teak and walnut veneers; Dimitrios Savva for oak planks and stucco; Amal Kumar for stucco; Rob Tuytel for flooring and leather; and Rico Cilliers and colormass for fabrics. Exterior views draw on Poly Haven’s [Residential Garden](https://polyhaven.com/a/residential_garden).
- **Noncommercial artwork.** The RoboAide Authors credit the celadon rinse cup, child’s basketball, whale board book, peg dolls and spinning top under CC BY-NC 4.0. The same label covers the care-room landscape, the ink-wash dining mural, sage hills and leaves in the child’s room, apricot moons and flowers in the nursery, and some shared textures and prints. The wall motifs use Qwen-Image-2.1 artwork. The cup and basketball use Qwen reference images and TRELLIS.2 meshes. The project also identifies SDXL base 1.0 among its source-image tools.

> Built with Qwen. Qwen is licensed under the Qwen RESEARCH LICENSE AGREEMENT, Copyright (c) 2026 Hangzhou Tongyi Laboratory Technology Co., Ltd. All Rights Reserved.

## Typography

The titles and comparison labels use [Inter Variable 4.001](https://rsms.me/inter/), designed by Rasmus Andersson, © 2016 The Inter Project Authors. In-scene labels and displays use Noto Sans SC 2.004-H2, © 2014–2021 Adobe, and DSEG7 Classic Bold 0.46, © 2018 Keshikan. These fonts use the [SIL Open Font License 1.1](https://openfontlicense.org/open-font-license-official-text/). The lettering is rendered into the images and videos; no font files are included.

These credits identify the named inputs, not a license for the finished media. The repository’s software license does not grant permission to redistribute the films or use them commercially.
