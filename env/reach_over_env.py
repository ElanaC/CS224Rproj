import numpy as np

from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
from robosuite.models.arenas import TableArena
from robosuite.models.objects import BoxObject
from robosuite.models.tasks import ManipulationTask
from robosuite.utils.placement_samplers import SequentialCompositeSampler, UniformRandomSampler

# MuJoCo objects[0]=distractor body, objects[1]=target body (colors follow body identity).
# With randomize_layout, which body is placed near vs far is swapped each episode.
COLOR_PALETTE = {
    "red": [1.0, 0.0, 0.0, 1.0],
    "green": [0.0, 1.0, 0.0, 1.0],
    "blue": [0.0, 0.0, 1.0, 1.0],
    "yellow": [1.0, 1.0, 0.0, 1.0],
}

LIFT_THRESHOLD = 0.04


class ReachOverEnv(ManipulationEnv):
    """
    Reach-over manipulation: distractor block between robot and target block.
    Language identifies the target color; reaching over the distractor is required.
    """

    def __init__(
        self,
        robots,
        env_configuration="default",
        controller_configs=None,
        gripper_types="default",
        base_types="default",
        initialization_noise="default",
        table_full_size=(0.8, 0.8, 0.05),
        table_friction=(1.0, 5e-3, 1e-4),
        use_camera_obs=True,
        use_object_obs=True,
        reward_scale=1.0,
        reward_shaping=False,
        has_renderer=False,
        has_offscreen_renderer=True,
        render_camera="frontview",
        render_collision_mesh=False,
        render_visual_mesh=True,
        render_gpu_device_id=-1,
        control_freq=20,
        lite_physics=True,
        horizon=1000,
        ignore_done=False,
        hard_reset=True,
        camera_names="agentview",
        camera_heights=256,
        camera_widths=256,
        camera_depths=False,
        camera_segmentations=None,
        renderer="mjviewer",
        renderer_config=None,
        seed=None,
        randomize_colors=True,
        randomize_layout=True,
        target_color=None,
        distractor_color=None,
    ):
        self.table_full_size = table_full_size
        self.table_friction = table_friction
        self.table_offset = np.array((0, 0, 0.8))
        self.reward_scale = reward_scale
        self.reward_shaping = reward_shaping
        self.use_object_obs = use_object_obs
        self.randomize_colors = randomize_colors
        self.randomize_layout = randomize_layout
        self._fixed_target_color = target_color
        self._fixed_distractor_color = distractor_color

        self.target_color_name = "red"
        self.distractor_color_name = "blue"
        self.instruction = "pick up the red block"
        self.target_is_far = True

        super().__init__(
            robots=robots,
            env_configuration=env_configuration,
            controller_configs=controller_configs,
            base_types=base_types,
            gripper_types=gripper_types,
            initialization_noise=initialization_noise,
            use_camera_obs=use_camera_obs,
            has_renderer=has_renderer,
            has_offscreen_renderer=has_offscreen_renderer,
            render_camera=render_camera,
            render_collision_mesh=render_collision_mesh,
            render_visual_mesh=render_visual_mesh,
            render_gpu_device_id=render_gpu_device_id,
            control_freq=control_freq,
            lite_physics=lite_physics,
            horizon=horizon,
            ignore_done=ignore_done,
            hard_reset=hard_reset,
            camera_names=camera_names,
            camera_heights=camera_heights,
            camera_widths=camera_widths,
            camera_depths=camera_depths,
            camera_segmentations=camera_segmentations,
            renderer=renderer,
            renderer_config=renderer_config,
            seed=seed,
        )

    def reward(self, action=None):
        return 1.0 if self._check_success() else 0.0

    def _load_model(self):
        super()._load_model()

        xpos = self.robots[0].robot_model.base_xpos_offset["table"](self.table_full_size[0])
        self.robots[0].robot_model.set_base_xpos(xpos)

        mujoco_arena = TableArena(
            table_full_size=self.table_full_size,
            table_friction=self.table_friction,
            table_offset=self.table_offset,
        )
        mujoco_arena.set_origin([0, 0, 0])

        # Half-sizes 0.015 m => 3 cm cubes (easier for Panda parallel-jaw gripper)
        block_half = [0.015, 0.015, 0.015]
        self.distractor = BoxObject(
            name="distractor",
            size_min=block_half,
            size_max=block_half,
            rgba=COLOR_PALETTE["blue"],
            rng=self.rng,
        )
        self.target = BoxObject(
            name="target",
            size_min=block_half,
            size_max=block_half,
            rgba=COLOR_PALETTE["red"],
            rng=self.rng,
        )
        # Order matters: index 0 = distractor, index 1 = target
        self.objects = [self.distractor, self.target]

        self.placement_initializer = SequentialCompositeSampler(name="ObjectSampler")
        self.placement_initializer.append_sampler(
            UniformRandomSampler(
                name="DistractorSampler",
                mujoco_objects=self.distractor,
                x_range=[-0.05, 0.05],
                y_range=[-0.15, -0.10],
                rotation=0,
                rotation_axis="z",
                ensure_object_boundary_in_range=False,
                ensure_valid_placement=True,
                reference_pos=self.table_offset,
                z_offset=0.01,
                rng=self.rng,
            )
        )
        self.placement_initializer.append_sampler(
            UniformRandomSampler(
                name="TargetSampler",
                mujoco_objects=self.target,
                x_range=[-0.05, 0.05],
                y_range=[-0.35, -0.30],
                rotation=0,
                rotation_axis="z",
                ensure_object_boundary_in_range=False,
                ensure_valid_placement=True,
                reference_pos=self.table_offset,
                z_offset=0.01,
                rng=self.rng,
            )
        )

        self.model = ManipulationTask(
            mujoco_arena=mujoco_arena,
            mujoco_robots=[robot.robot_model for robot in self.robots],
            mujoco_objects=self.objects,
        )

    def _setup_references(self):
        super()._setup_references()
        self.distractor_body_id = self.sim.model.body_name2id(self.distractor.root_body)
        self.target_body_id = self.sim.model.body_name2id(self.target.root_body)

    def _sample_colors(self):
        colors = list(COLOR_PALETTE.keys())
        if self._fixed_target_color is not None:
            target = self._fixed_target_color
        elif self.randomize_colors:
            target = self.rng.choice(colors)
        else:
            target = "red"

        remaining = [c for c in colors if c != target]
        if self._fixed_distractor_color is not None:
            distractor = self._fixed_distractor_color
        elif self.randomize_colors:
            distractor = self.rng.choice(remaining)
        else:
            distractor = "blue"

        return target, distractor

    def _set_object_color(self, obj, color_name):
        rgba = np.array(COLOR_PALETTE[color_name], dtype=np.float64)
        geom_names = list(obj.visual_geoms) + list(obj.contact_geoms)
        for geom_name in dict.fromkeys(geom_names):
            gid = self.sim.model.geom_name2id(geom_name)
            self.sim.model.geom_rgba[gid] = rgba

    def _reset_internal(self):
        super()._reset_internal()

        self.target_color_name, self.distractor_color_name = self._sample_colors()
        self.instruction = f"pick up the {self.target_color_name} block"
        self._set_object_color(self.target, self.target_color_name)
        self._set_object_color(self.distractor, self.distractor_color_name)

        if not self.deterministic_reset:
            near, far = list(self.placement_initializer.sample().values())
            (near_pos, near_quat, _), (far_pos, far_quat, _) = near, far
            swap = self.randomize_layout and self.rng.random() < 0.5
            if swap:
                target_pos, target_quat = near_pos, near_quat
                distractor_pos, distractor_quat = far_pos, far_quat
            else:
                target_pos, target_quat = far_pos, far_quat
                distractor_pos, distractor_quat = near_pos, near_quat
            for obj, pos, quat in (
                (self.distractor, distractor_pos, distractor_quat),
                (self.target, target_pos, target_quat),
            ):
                self.sim.data.set_joint_qpos(
                    obj.joints[0], np.concatenate([np.array(pos), np.array(quat)])
                )
            self.sim.forward()
            tgt = self.sim.data.body_xpos[self.target_body_id]
            dist = self.sim.data.body_xpos[self.distractor_body_id]
            self.target_is_far = float(tgt[1]) < float(dist[1])

    def _object_lifted(self, body_id):
        height = self.sim.data.body_xpos[body_id][2]
        table_height = self.model.mujoco_arena.table_offset[2]
        return height > table_height + LIFT_THRESHOLD

    def _check_success(self):
        return self._object_lifted(self.target_body_id)

    def _check_distractor_success(self):
        return self._object_lifted(self.distractor_body_id)

    def get_object_positions(self):
        return {
            "distractor": np.array(self.sim.data.body_xpos[self.distractor_body_id]),
            "target": np.array(self.sim.data.body_xpos[self.target_body_id]),
        }

    def get_gripper_position(self):
        site_id = self.robots[0].eef_site_id
        if isinstance(site_id, dict):
            site_id = next(iter(site_id.values()))
        elif isinstance(site_id, str):
            site_id = self.sim.model.site_name2id(site_id)
        return np.array(self.sim.data.site_xpos[int(site_id)])

    def get_gripper_object_distances(self) -> dict[str, float]:
        """XY gripper distance (m) to target and distractor block centers."""
        gripper_xy = self.get_gripper_position()[:2]
        objs = self.get_object_positions()
        return {
            "target": float(np.linalg.norm(gripper_xy - objs["target"][:2])),
            "distractor": float(np.linalg.norm(gripper_xy - objs["distractor"][:2])),
        }
