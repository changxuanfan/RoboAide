# RoboCare media credits

[The RoboCare Authors](https://github.com/changxuanfan/RoboCare) · [Project notices](https://github.com/changxuanfan/RoboCare/blob/main/NOTICE) · [Asset collection](https://huggingface.co/datasets/fanchangxuan/robocare-assets)

## The 48-second animation

The opening pairs an older adult and a child in separate scenes. The AVIF and WebP versions show the same staged sequence, not an agent run. The still for reduced motion uses the opening frame.

- **Requests.** The ball game is separate from the wardrobe task in the README. “Closer to the bed.” was written for the animation. It is not a task instruction or a model response.
- **House and objects.** The six markers identify rooms, not a route. The closing grid combines 55 separately staged object studies. The RoboCare Authors drew the opening icons and the television’s “OPERA” graphic. They credit the living-room TV graphics under CC BY 4.0 and the celadon teapot under CC BY-NC 4.0 (Built with Qwen).
- **Collision shapes.** In the bottle handoff, blue marks selected shapes on G1’s hand and wrist, amber the bottle. The six-room comparison pairs each scene with selected MuJoCo shapes at the same camera angle. The shape view omits people. The nursery shows a staged turn of the crib mobile: the hoop, cords and five animals turn together on one hanger in the proposed contact model. The colors show geometry, not touch or force.

## Still images

- **Nap time.** The rattle and tissues illustrate an earlier nursery layout. The still is staged.
- **Robot view.** RoboCare rendered two full frames from the simulated head camera of PAL Robotics’ TIAGo Dual in an unoccupied scene. Only the head angle changes. The camera mount is a project estimate, not a hardware calibration. The robot model is adapted from [TIAGo++ in Google DeepMind’s MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/370c43965323c0944b433b202aac5058b5f907a9/pal_tiago_dual) ([Apache 2.0](https://github.com/google-deepmind/mujoco_menagerie/blob/370c43965323c0944b433b202aac5058b5f907a9/pal_tiago_dual/LICENSE)).
- **Flowerpot.** The two pot comparisons use *flower_pot_002* from OmniObject3D, OpenXDLab (Wu et al., CVPR 2023), credited under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) in the asset collection. RoboCare resized the texture and used a separate studio camera to render the surface and 58 convex collision shapes at matching scale and angle. Blue shading and fine lines distinguish collision shapes, not forces. Neither comparison tests whether a robot can safely move the pot.

## Scene and model credits

The RoboCare Authors adapted and rendered original and third-party models and materials. These credits include scene assets that may be outside the final crop. The project identifies its task and scene data as [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Individual assets retain their own terms.

- **Scanned objects.** Bird rattle (*BIRD_RATTLE*) and beige teddy bear (*Lovable_Huggable_Cuddly_Boutique_Teddy_Bear_Beige*), Google LLC, Google Scanned Objects; dry tissue pack and lemon, OmniObject3D (Wu et al., CVPR 2023). The collection credits these under CC BY 4.0.
- **Figures and robot.** MakeHuman community meshes and assets ([CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)), shaped using Anny by NAVER ([Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0)). Unitree G1 from Google DeepMind’s [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/370c43965323c0944b433b202aac5058b5f907a9/unitree_g1), © 2016–2023 HangZhou YuShu TECHNOLOGY CO., LTD. (Unitree Robotics), [BSD 3-Clause](https://github.com/google-deepmind/mujoco_menagerie/blob/370c43965323c0944b433b202aac5058b5f907a9/unitree_g1/LICENSE). No endorsement is implied.
- **Nursery and kitchen.** The RoboCare Authors created the crib mobile, bottle and egg slicer. The catalog lists the mobile and three framed nursery prints under CC BY 4.0. The animation shows earlier models credited under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), including the original prints (hares, sleeping fox and dandelions) and the five felt animal models (fox, sheep, whale, bird and bear). The RoboCare Authors credit the prints and felt animals as “Built with Qwen.” The mobile comparison keeps that artwork while revising the collision geometry. The [Woodland replacements](docs/crib-mobile.md) shipped in 1.0.0 are separate CC BY 4.0 works.
- **Scans and props.** The scene library includes conversions from NVIDIA SimReady, projectsim SimReady, ForgeCAD SimReady, ALLSIDES, OmniObject3D (Wu et al., CVPR 2023), Amazon Berkeley Objects and Google Scanned Objects (CC BY 4.0), ArtVIP by X-Humanoid (Apache 2.0) and Poly Haven (CC0).
- **Materials.** The RoboCare Authors resized and re-graded [ambientCG](https://ambientcg.com/) and [Poly Haven](https://polyhaven.com/) sources (CC0). Credits include Jenelle van Heerden for oak, teak and walnut veneers; Dimitrios Savva for oak planks and stucco; Amal Kumar for stucco; Rob Tuytel for flooring and leather; and Rico Cilliers and colormass for fabrics. Exterior views draw on Poly Haven’s [Residential Garden](https://polyhaven.com/a/residential_garden).
- **Noncommercial artwork.** The RoboCare Authors credit the celadon rinse cup, child’s basketball, nursery board books (including the whale), peg dolls and spinning top under CC BY-NC 4.0. The same label covers the care-room landscape, the ink-wash dining mural, sage hills and leaves in the child’s room, apricot moons and flowers in the nursery, and some shared textures and prints. The wall motifs, nursery prints and board book covers use Qwen-Image-2.1 artwork. The cup and basketball use Qwen reference images and TRELLIS.2 meshes. The project also identifies SDXL base 1.0 among its source-image tools.

> Built with Qwen. Qwen is licensed under the Qwen RESEARCH LICENSE AGREEMENT, Copyright (c) 2026 Hangzhou Tongyi Laboratory Technology Co., Ltd. All Rights Reserved.

## Typography

The titles and comparison labels use [Inter Variable 4.001](https://rsms.me/inter/), designed by Rasmus Andersson, © 2016 The Inter Project Authors. In-scene labels and displays use Noto Sans SC 2.004-H2, © 2014–2021 Adobe, and DSEG7 Classic Bold 0.46, © 2018 Keshikan. These fonts use the [SIL Open Font License 1.1](https://openfontlicense.org/open-font-license-official-text/). The lettering is rendered into the images; no font files are included.

These credits identify the named inputs, not a license for the finished media. The repository’s software license does not cover the finished images or animation.
