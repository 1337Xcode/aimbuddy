"""The universal model's labelling rules (training/universal): who is the player's own character, what is fixed on the
screen, which teachers' boxes make a player, and how a square is cut and painted."""

import importlib.util
import random
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "universal"))

HAS_OPENCV = importlib.util.find_spec("cv2") is not None and importlib.util.find_spec("numpy") is not None
if HAS_OPENCV:
    import cv2
    import numpy as np

    import cut_squares  # noqa: E402
    import flat_marks  # noqa: E402
    import fusion  # noqa: E402
    import hud  # noqa: E402
    import own_character  # noqa: E402
    import sources  # noqa: E402

import dragondata  # noqa: E402


def figure(top_bgr, bottom_bgr):
    """A 200 x 200 picture of a figure at [60, 20, 140, 180]: one colour above its middle, another below."""
    image = np.zeros((200, 200, 3), np.uint8)
    image[20:100, 60:140] = top_bgr
    image[100:180, 60:140] = bottom_bgr
    return image


@unittest.skipUnless(HAS_OPENCV, "the universal pipeline needs opencv and numpy")
class MotionBlurTest(unittest.TestCase):
    def test_a_sideways_smear_blurs_upright_edges_and_keeps_level_ones(self):
        image = np.zeros((64, 64, 3), np.uint8)
        image[:, 32:] = 255           # an upright edge
        image[48:, :] = 128           # a level one below it
        smeared = cut_squares.line_blur(image, 11, 0.0)
        self.assertTrue(0 < smeared[20, 30, 0] < 255)   # beside the upright edge: grey now
        self.assertEqual(int(smeared[47, 10, 0]), 0)     # above the level edge: still black
        self.assertEqual(int(smeared[52, 10, 0]), 128)   # below it: still the same grey

    def test_a_radial_smear_keeps_the_middle_and_blurs_the_rim(self):
        image = np.zeros((101, 101, 3), np.uint8)
        image[::4, :] = 255           # level stripes
        smeared = cut_squares.radial_blur(image, 0.08)
        self.assertEqual(int(smeared[50, 50, 0]), int(image[50, 50, 0]))   # the middle does not move
        rim = smeared[2:8, 40:60, 0].astype(np.int32)
        self.assertLess(int(rim.max() - rim.min()), 200)                   # the stripes near the rim run together

    def test_every_kind_of_blur_comes_up(self):
        rng = random.Random(3)
        kinds = {rng.choices([k for k, _ in cut_squares.BLUR_KINDS],
                             weights=[w for _, w in cut_squares.BLUR_KINDS])[0] for _ in range(200)}
        self.assertEqual(kinds, {"any", "sideways", "radial"})


@unittest.skipUnless(HAS_OPENCV, "the universal pipeline needs opencv and numpy")
class OwnCharacterTest(unittest.TestCase):
    def test_a_tall_figure_low_in_the_middle_stands_in_the_own_place(self):
        # a 1280 x 720 frame: the third-person camera draws the player low and a little left of the middle
        self.assertTrue(own_character.in_own_place([520, 380, 660, 720], 1280, 720))

    def test_an_enemy_up_the_screen_or_off_to_the_side_does_not(self):
        self.assertFalse(own_character.in_own_place([700, 300, 730, 380], 1280, 720))    # small, mid height
        self.assertFalse(own_character.in_own_place([1100, 400, 1240, 720], 1280, 720))  # tall and low, at the edge

    def test_a_look_seen_in_many_frames_is_the_own_character_and_a_passing_one_is_not(self):
        own = own_character.look_of(figure((0, 0, 200), (80, 40, 40)), [60, 20, 140, 180])
        enemy = own_character.look_of(figure((0, 180, 0), (0, 200, 200)), [60, 20, 140, 180])
        decisions = own_character.own_candidates([own] * 20 + [enemy] * 2)
        self.assertEqual(decisions, [True] * 20 + [False] * 2)

    def test_a_piece_of_the_own_character_is_part_of_it_and_a_far_player_over_its_shoulder_is_not(self):
        own = [500, 300, 620, 700]
        self.assertTrue(own_character.is_part_of(own, [500, 520, 620, 700]))    # what a kill banner leaves in view
        self.assertFalse(own_character.is_part_of(own, [590, 290, 625, 350]))   # small, far behind it, sticking out
        self.assertFalse(own_character.is_part_of(own, [640, 300, 760, 700]))   # beside it
        self.assertTrue(own_character.is_part_of(own, [585, 450, 615, 520]))    # its gun, taken for a person

    def test_a_far_player_sticking_out_over_the_own_characters_box_is_unsure(self):
        own = [500, 300, 620, 700]
        far = [590, 290, 625, 350]   # 71% of it over the box, the rest above and beside it
        self.assertFalse(own_character.is_part_of(own, far))
        self.assertTrue(own_character.is_mostly_over(own, far))


@unittest.skipUnless(HAS_OPENCV, "the universal pipeline needs opencv and numpy")
class FixedOnScreenTest(unittest.TestCase):
    def test_a_box_that_comes_back_at_one_place_is_part_of_the_screen_and_a_runner_is_not(self):
        button = [(index, [1100, 500, 1150, 560]) for index in range(10)]
        runner = [(index, [100 + 30 * index, 300, 140 + 30 * index, 400]) for index in range(10)]
        self.assertEqual(hud.fixed_on_screen(button + runner, 100), [True] * 10 + [False] * 10)


@unittest.skipUnless(HAS_OPENCV, "the universal pipeline needs opencv and numpy")
class TeacherEvidenceTest(unittest.TestCase):
    def test_two_models_on_one_person_make_one_player(self):
        people = fusion.people_in({"sunxds": [[100, 100, 140, 200, 0.30, 0]], "coco": [[102, 98, 141, 203, 0.60, 0]]})
        self.assertEqual(len(people), 1)
        self.assertEqual(people[0].scores, {"sunxds": 0.30, "coco": 0.60})
        self.assertTrue(people[0].is_player())

    def test_the_coco_model_alone_makes_a_person_nobody_can_vouch_for(self):
        people = fusion.people_in({"coco": [[100, 100, 140, 200, 0.60, 0]]})
        self.assertFalse(people[0].is_player())
        self.assertTrue(people[0].is_unsure())

    def test_two_own_character_boxes_of_one_model_are_one_vote(self):
        people = fusion.people_in({"gen2": [[100, 100, 140, 200, 0.70, 2], [104, 108, 144, 212, 0.60, 2]]})
        self.assertEqual(len(people), 1)
        self.assertEqual(people[0].own_votes, 1)

    def test_both_trained_models_calling_it_the_own_character_are_two_votes(self):
        people = fusion.people_in({"gen2": [[100, 100, 140, 200, 0.70, 2]], "sunft": [[101, 100, 140, 201, 0.60, 2]]})
        self.assertEqual(people[0].own_votes, 2)


@unittest.skipUnless(HAS_OPENCV, "the universal pipeline needs opencv and numpy")
class GameTeacherTest(unittest.TestCase):
    """A frame the game's own teacher has seen ("game" in its boxes) is judged by that teacher first."""

    def test_the_game_teacher_sure_on_its_own_makes_a_player(self):
        people = fusion.people_in({"game": [[100, 100, 140, 200, 0.55, 0]], "sunxds": []})
        self.assertTrue(people[0].is_player())

    def test_the_game_teacher_half_sure_needs_the_general_teachers(self):
        alone = fusion.people_in({"game": [[100, 100, 140, 200, 0.30, 0]]})
        helped = fusion.people_in({"game": [[100, 100, 140, 200, 0.30, 0]], "sunxds": [[101, 99, 140, 201, 0.30, 0]]})
        self.assertFalse(alone[0].is_player())
        self.assertTrue(alone[0].is_unsure())
        self.assertTrue(helped[0].is_player())

    def test_the_general_teachers_alone_make_a_person_unsure_at_most(self):
        people = fusion.people_in({"game": [], "sunxds": [[100, 100, 140, 200, 0.60, 0]]})
        self.assertFalse(people[0].is_player())
        self.assertTrue(people[0].is_unsure())

    def test_what_the_general_teachers_are_only_unsure_of_is_background(self):
        # the COCO model alone on the player's own gun: grey without a game teacher, background with one
        people = fusion.people_in({"game": [], "coco": [[100, 100, 140, 200, 0.60, 0]]})
        self.assertFalse(people[0].is_player())
        self.assertFalse(people[0].is_unsure())

    def test_the_game_teachers_box_is_the_persons_box(self):
        people = fusion.people_in({"game": [[100, 100, 140, 200, 0.40, 0]], "sunxds": [[104, 96, 146, 206, 0.90, 0]]})
        self.assertEqual(len(people), 1)
        self.assertEqual(people[0].box, [100, 100, 140, 200])


@unittest.skipUnless(HAS_OPENCV, "the universal pipeline needs opencv and numpy")
class SourcesTest(unittest.TestCase):
    def test_squares_of_pc_sets_and_first_person_games_are_first_person(self):
        self.assertEqual(sources.camera_of("pc_csgo-videogame_x_0"), "first")
        self.assertEqual(sources.camera_of("standoff2_k_hwCeTVXP8_0001330_2"), "first")
        self.assertEqual(sources.camera_of("freefire_5mJrCitRC_w_0000060_0"), "third")
        self.assertEqual(sources.camera_of("pubgm_chunk_000_0000015_1"), "third")


class DragonDataTest(unittest.TestCase):
    def test_a_polygon_becomes_the_box_round_it_and_a_box_stays_as_it_is(self):
        self.assertEqual(dragondata.box_line("1 0.2 0.3 0.4 0.3 0.4 0.7 0.2 0.7"),
                         "1 0.300000 0.500000 0.200000 0.400000")
        self.assertEqual(dragondata.box_line("0 0.5 0.5 0.1 0.2"), "0 0.5 0.5 0.1 0.2")

    def test_whole_days_go_to_one_split_and_altered_copies_of_test_days_are_left_out(self):
        test_day = Path("screenshot_2026-09-13_14-12-46_png.rf.abc.jpg")
        valid_day = Path("screenshot_2026-09-20_19-02-05_png.rf.abc.jpg")
        train_day = Path("screenshot_2026-09-08_18-28-01_png.rf.abc.jpg")
        self.assertIsNone(dragondata.split_of("train", test_day))
        self.assertEqual(dragondata.split_of("valid", test_day), "test")
        self.assertEqual(dragondata.split_of("test", valid_day), "valid")
        self.assertEqual(dragondata.split_of("test", train_day), "train")


@unittest.skipUnless(HAS_OPENCV, "the universal pipeline needs opencv and numpy")
class FlatMarkTest(unittest.TestCase):
    def test_a_figure_in_one_flat_colour_is_a_mark(self):
        image = np.zeros((200, 200, 3), np.uint8)
        image[40:180, 70:130] = (0, 220, 230)   # the yellow a broadcast draws a hidden player in
        self.assertTrue(flat_marks.is_flat_mark(image, [65, 35, 135, 185]))

    def test_a_shaded_many_coloured_figure_is_not(self):
        image = np.zeros((200, 200, 3), np.uint8)
        image[40:180, 70:130] = np.random.default_rng(1).integers(0, 256, (140, 60, 3), dtype=np.uint8)
        self.assertFalse(flat_marks.is_flat_mark(image, [65, 35, 135, 185]))


@unittest.skipUnless(HAS_OPENCV, "the universal pipeline needs opencv and numpy")
class FrameLabelsTest(unittest.TestCase):
    def setUp(self):
        self.own = fusion.Person(box=[500, 300, 620, 700], scores={"sunxds": 0.6})
        # a close player both trained models take for the own character, as they learned from the first labels
        self.beside = fusion.Person(box=[700, 300, 800, 700], scores={"sunxds": 0.5, "gen2": 0.7, "sunft": 0.7},
                                    own_votes=2)
        self.piece = fusion.Person(box=[500, 520, 620, 700], scores={"sunxds": 0.4})

    def test_someone_beside_the_own_character_is_a_player_and_a_piece_of_it_is_left_alone(self):
        found = [self.own, self.beside, self.piece]
        labels = cut_squares.frame_labels(1, found, [False] * 3, {(1, 0)}, {(1, 0), (1, 1)}, set(), self.own.box, {})
        self.assertEqual(labels.own, [self.own.box])
        self.assertEqual(labels.bodies, [self.beside.box])
        self.assertEqual(labels.grey, [])

    def test_someone_in_its_place_when_it_is_not_seen_is_unsure(self):
        labels = cut_squares.frame_labels(2, [self.beside], [False], set(), {(2, 0)}, set(), self.own.box, {})
        self.assertEqual(labels.bodies, [])
        self.assertEqual(labels.grey, [self.beside.box])

    def test_a_player_fixed_on_the_screen_is_unsure(self):
        labels = cut_squares.frame_labels(3, [self.beside], [False], set(), set(), {(3, 0)}, None, {})
        self.assertEqual(labels.grey, [self.beside.box])

    def test_a_first_person_game_has_no_own_character_to_take_a_close_player_for(self):
        third = cut_squares.frame_labels(4, [self.beside], [False], set(), set(), set(), None, {})
        first = cut_squares.frame_labels(4, [self.beside], [False], set(), set(), set(), None, {}, first_person=True)
        self.assertEqual(third.grey, [self.beside.box])
        self.assertEqual(first.bodies, [self.beside.box])

    def test_a_small_third_person_figure_the_coco_model_does_not_see_is_unsure(self):
        icon = fusion.Person(box=[100, 600, 130, 650], scores={"gen2": 0.8, "sunft": 0.7})
        far = fusion.Person(box=[100, 600, 130, 650], scores={"gen2": 0.8, "sunft": 0.7, "coco": 0.5})
        third = cut_squares.frame_labels(5, [icon, far], [False] * 2, set(), set(), set(), None, {}, frame_height=720)
        first = cut_squares.frame_labels(5, [icon], [False], set(), set(), set(), None, {}, first_person=True,
                                         frame_height=720)
        self.assertEqual(third.grey, [icon.box])
        self.assertEqual(third.bodies, [far.box])
        self.assertEqual(first.bodies, [icon.box])

    def test_the_camera_data_files_list_each_square_once_by_its_game(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            for split, names in (("train", ("pc_apex_1_0", "standoff2_v_0000060_0", "freefire_v_0000060_0")),
                                 ("val", ("pubgm_v_0000030_1",))):
                (out / "images" / split).mkdir(parents=True)
                for name in names:
                    (out / "images" / split / f"{name}.jpg").write_bytes(b"")
            cut_squares.write_data_files(out)
            self.assertEqual((out / "train_first.txt").read_text().split(),
                             ["./images/train/pc_apex_1_0.jpg", "./images/train/standoff2_v_0000060_0.jpg"])
            self.assertEqual((out / "train_third.txt").read_text().split(), ["./images/train/freefire_v_0000060_0.jpg"])
            self.assertEqual((out / "val_first.txt").read_text(), "")
            self.assertIn("train: train_third.txt", (out / "data_third.yaml").read_text())


@unittest.skipUnless(HAS_OPENCV, "the universal pipeline needs opencv and numpy")
class SquareTest(unittest.TestCase):
    def test_a_head_filling_a_square_box_is_a_face_card(self):
        lines = [(0, [40, 40, 60, 62]), (1, [45, 42, 55, 52])]
        self.assertTrue(cut_squares.shows_face(lines))

    def test_a_standing_player_with_a_small_head_is_kept(self):
        lines = [(0, [40, 20, 50, 60]), (1, [42, 20, 48, 26])]
        self.assertFalse(cut_squares.shows_face(lines))

    def test_the_part_inside_the_square_and_its_share(self):
        part, visible = cut_squares.clip_to([90, 0, 110, 40], 0, 0, 100)   # half of it left of the edge at 100
        self.assertEqual(part, [90, 0, 100, 40])
        self.assertAlmostEqual(visible, 0.5)

    def test_a_box_outside_the_square_has_no_part(self):
        part, visible = cut_squares.clip_to([120, 0, 140, 40], 0, 0, 100)
        self.assertIsNone(part)
        self.assertEqual(visible, 0.0)

    def test_grey_paint_never_covers_a_labelled_player(self):
        frame = np.full((400, 400, 3), 50, np.uint8)
        frame[100:300, 100:200] = 200
        labels = cut_squares.Labels()
        labels.bodies = [[100, 100, 200, 300]]
        labels.grey = [[150, 150, 250, 250]]   # an unsure box on the player's arm and beyond
        with tempfile.TemporaryDirectory() as folder:
            out = (Path(folder), Path(folder))
            count = cut_squares.write_square(frame, (0, 0, 400), labels, out, "square", random.Random(1), augment=False)
            picture = cv2.imread(str(Path(folder) / "square.jpg")).astype(np.float32)
            written = (Path(folder) / "square.txt").read_text()
        self.assertEqual(count, 1)
        self.assertEqual(written, "0 0.375000 0.500000 0.250000 0.500000\n")
        # 400 px squares are written at 320 px: the player is x 80-160, y 80-240; the grey part outside it x 160-200
        self.assertGreater(picture[96:224, 88:152].mean(), 190)
        self.assertLess(abs(picture[128:192, 168:192].mean() - 114), 6)

    def test_grey_paint_never_covers_a_labelled_head(self):
        frame = np.full((400, 400, 3), 50, np.uint8)
        frame[100:300, 100:200] = 200   # the body
        frame[80:120, 130:170] = 230    # its head, sticking out above the body box
        labels = cut_squares.Labels()
        labels.bodies = [[100, 100, 200, 300]]
        labels.heads = [[130, 80, 170, 120]]
        labels.grey = [[60, 40, 240, 100]]   # an unsure box just above the player
        with tempfile.TemporaryDirectory() as folder:
            out = (Path(folder), Path(folder))
            cut_squares.write_square(frame, (0, 0, 400), labels, out, "square", random.Random(1), augment=False)
            picture = cv2.imread(str(Path(folder) / "square.jpg")).astype(np.float32)
        # 400 px are written at 320: the head's part above the body is x 104-136, y 64-80
        self.assertGreater(picture[66:78, 108:132].mean(), 215)

    def test_a_cover_from_below_leaves_a_head_above_the_body_whole(self):
        for seed in range(30):
            crop = np.full((320, 320, 3), 50, np.uint8)
            lines = [(0, [100, 60, 160, 260]), (1, [120, 54, 140, 80])]
            covered = cut_squares.cover_one(crop, lines, random.Random(seed))
            heads = [part for cls, part in covered if cls == 1]
            body = [part for cls, part in covered if cls == 0][0]
            if body[3] < 260 and body[0] == 100 and body[2] == 160:   # covered from below
                self.assertEqual(heads, [[120, 54, 140, 80]])
                return
        self.fail("no seed covered the body from below")

    def test_a_covered_player_keeps_a_label_on_what_stays_in_view(self):
        for seed in range(12):
            crop = np.full((320, 320, 3), 50, np.uint8)
            crop[60:260, 100:160] = 200
            lines = cut_squares.cover_one(crop, [(0, [100, 60, 160, 260])], random.Random(seed))
            self.assertEqual(len(lines), 1)
            a, b, c, d = lines[0][1]
            self.assertTrue(100 <= a and 60 <= b and c <= 160 and d <= 260)
            self.assertTrue(0.39 <= (c - a) * (d - b) / (60 * 200) <= 0.71)
            covered = np.ones((320, 320), bool)
            covered[int(b):int(d), int(a):int(c)] = False
            covered[:60] = covered[260:] = covered[:, :100] = covered[:, 160:] = False
            # the covering piece comes from the empty scenery round the player
            self.assertLess(crop[covered].mean(), 60)


if __name__ == "__main__":
    unittest.main()
