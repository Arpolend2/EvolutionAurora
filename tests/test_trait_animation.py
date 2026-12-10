import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from generate_trait_animation import CARD_FIRST_FRAME_NAMES, card_illustration, illustration
from stabilized_artwork import relight
from tail_loss_artwork import BODY_TRACK


def frames(name):
    sheet = Image.open(ROOT / "assets" / "art" / ("animated-" + name + ".png"))
    width, height = {"large": (250, 145), "predator": (65, 74),
                     "fat": (78, 70)}.get(name, (250, 129))
    return [
        np.asarray(sheet.crop(((i % 8) * width, (i // 8) * height,
                               (i % 8 + 1) * width, (i // 8 + 1) * height)))
        for i in range((sheet.height // height) * 8)
    ]


class TraitAnimationTest(unittest.TestCase):
    def test_remaining_animations_start_with_their_card_art(self):
        for name in CARD_FIRST_FRAME_NAMES:
            with self.subTest(name=name):
                reference = card_illustration(name)
                size = (65, 74) if name == "predator" else (250, 129)
                # The whole scene is relit in every frame, the card pose included.
                reference = np.asarray(relight(reference.resize(size, Image.Resampling.LANCZOS)))
                np.testing.assert_array_equal(frames(name)[0], reference)

    def test_fixed_layers_stay_still_while_the_action_remains_visible(self):
        for name, fixed, moving in (
                ("poisonous", np.s_[:, :154], np.s_[35:122, 161:180]),
                ("hibernation", np.s_[:, :166], np.s_[:32, 173:216]),
                ("sharp-vision", np.s_[5:17, 108:167], np.s_[39:97, 90:176]),
                ("communication", np.s_[53:, :], np.s_[10:48, 85:161]),
                ("burrowing", np.s_[96:, :], np.s_[:77, :]),
                ("camouflage", np.s_[51:91, 156:183], np.s_[10:49, 74:145])):
            sprites = frames(name)
            for i, sprite in enumerate(sprites[1:], 1):
                with self.subTest(name=name, frame=i):
                    before, after = sprites[0][fixed][..., 3], sprite[fixed][..., 3]
                    ink = (before > 24) | (after > 24)
                    # The relit halo of a nearby moving stroke may shift slightly.
                    np.testing.assert_allclose(after[ink], before[ink], rtol=0, atol=5)
            self.assertTrue(any(not np.array_equal(sprite[moving][..., 3], sprites[1][moving][..., 3])
                                for sprite in sprites[2:]), name)
        # Both fish swim on the spot: they part vertically and then close again.
        fish = frames("symbiosis")
        small = [np.nonzero(sprite[70:, 105:175, 3] > 150)[0].mean() for sprite in fish]
        top = [np.nonzero(sprite[:, 120:200, 3].max(1) > 150)[0][0] for sprite in fish]
        self.assertGreater(small[8] - small[0], 8)
        self.assertLess(top[8], top[0] - 3)
        self.assertLess(abs(small[15] - small[0]), 1)
        for sprite in fish:
            self.assertGreater(np.count_nonzero(sprite[87:125, 94:172, 3] > 120), 90)

    def test_sleep_letters_appear_in_order(self):
        sprites = frames("hibernation")
        for i, (x, y) in enumerate(((175, 23), (187, 14), (202, 5))):
            with self.subTest(letter=i):
                visible = [j for j, sprite in enumerate(sprites)
                           if sprite[y:y + 8, x:x + 8, 3].max() > 160]
                self.assertEqual(visible[0], 3 + 3 * i)
                self.assertIn(9, visible)

    def test_silhouette_motion_keeps_a_consistent_origin(self):
        def bounds(sprite):
            y, x = np.where(sprite[:, :, 3] > 110)
            return x.min(), y.min(), x.max(), y.max()

        for name in ("mimicry", "burrowing"):
            bottoms = [bounds(sprite)[3] for sprite in frames(name)]
            self.assertLessEqual(max(bottoms) - min(bottoms), 4, name)

    def test_large_walks_smoothly_without_deforming_the_body(self):
        sprites = frames("large")
        self.assertEqual(len(sprites), 16)

        reference = illustration(ROOT / "assets" / "cards" / "large-fat.png", (0, 160, 612, 516))
        reference = np.asarray(relight(reference.resize((250, 145), Image.Resampling.LANCZOS)))
        # Each of the two forward strides ends in the card pose.
        np.testing.assert_array_equal(sprites[0], reference)
        np.testing.assert_array_equal(sprites[8], reference)

        # The scene follows the dinosaur: its head never moves.
        for sprite in sprites:
            np.testing.assert_array_equal(sprite[:65, :, 3], reference[:65, :, 3])

    def test_large_moves_all_four_legs_and_steps_on_the_turtle(self):
        sprites = frames("large")

        def connected_lower_edge(sprite):
            mask = sprite[74:141, :113, 3] > 140
            first = (0, np.flatnonzero(mask[0])[0])
            seen, queue = {first}, [first]
            for y, x in queue:
                for point in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                    ny, nx = point
                    if (0 <= ny < mask.shape[0] and 0 <= nx < mask.shape[1]
                            and mask[point] and point not in seen):
                        seen.add(point)
                        queue.append(point)
            return max(y for y, _ in seen) + 74

        for i, sprite in enumerate(sprites):
            with self.subTest(frame=i):
                self.assertGreaterEqual(connected_lower_edge(sprite), 125)
        self.assertLess(connected_lower_edge(sprites[5]), 130)
        self.assertGreaterEqual(connected_lower_edge(sprites[8]), 138)

        def foot_bottom(frame, left, right):
            return np.where(sprites[frame][120:, left:right, 3] > 145)[0].max() + 120

        for frame, planted, lifted in ((2, (113, 125), (107, 122)),
                                       (5, (133, 153), (134, 151)),
                                       (2, (152, 173), (152, 170))):
            self.assertGreaterEqual(foot_bottom(0, *planted) - foot_bottom(frame, *lifted), 6)

        # The turtle drifts right toward the planted front foot.
        drift = (0, 2, 5, 7, 10, 12, 14, 17) + (0,) * 8
        turtle_head = [np.count_nonzero(sprite[132:141, 62 + x:70 + x, 3] > 140)
                       for sprite, x in zip(sprites, drift)]
        self.assertEqual(turtle_head[0], 0)
        self.assertGreater(min(turtle_head[1:8]), 15)
        self.assertEqual(max(turtle_head[8:]), 0)
        self.assertTrue(np.any(sprites[8][135:140, 90:97, 3] > 140))
        # The second stride repeats the first: it keeps walking forward.
        for frame in range(1, 8):
            np.testing.assert_array_equal(sprites[frame + 8][65:, 110:, 3],
                                          sprites[frame][65:, 110:, 3])

    def test_running_starts_on_card_and_keeps_planted_feet_still(self):
        sprites = frames("running")
        self.assertEqual(len(sprites), 96)
        reference = illustration(ROOT / "assets" / "cards" / "running-single.png", (0, 200, 612, 516))
        card = np.asarray(reference.resize((250, 129), Image.Resampling.LANCZOS))[:, :, 3] > 80
        start = sprites[0][:, :, 3] > 80
        self.assertGreater((card & start).sum() / (card | start).sum(), 0.25)
        self.assertTrue(any(sprite[:, :, 3].max() == 0 for sprite in sprites))

        whole = [sprite[:, :, 3].max() > 120 and sprite[:, :4, 3].max() == 0
                 and sprite[:, -4:, 3].max() == 0 for sprite in sprites]
        bottoms = [np.nonzero(sprite[:, :, 3].max(axis=1) > 120)[0].max()
                   for sprite, visible in zip(sprites, whole) if visible]
        self.assertLessEqual(max(bottoms) - min(bottoms), 2)

        planted = 0
        for i in range(95):
            if not (whole[i] and whole[i + 1]):
                continue
            first, second = (sprites[j][-36:-26, :, 3].astype(float) / 255 for j in (i, i + 1))
            if np.minimum(first, second).sum() / min(first.sum(), second.sum()) > 0.45:
                planted += 1
        self.assertGreaterEqual(planted, 10)
    def test_swimming_moves_foot_and_water(self):
        sprites = frames("swimming")
        self.assertEqual(len(sprites), 16)
        with Image.open(ROOT / "assets" / "cards" / "swimming-single.png") as card:
            reference = np.asarray(card.convert("RGB").crop((0, 200, 612, 516))
                                   .resize((250, 129), Image.Resampling.LANCZOS), dtype=float)
        sprite = sprites[0].astype(float)
        alpha = sprite[..., 3:] / 255
        composite = sprite[..., :3] * alpha + np.array([1, 32, 1]) * (1 - alpha)
        self.assertLess(np.abs(composite - reference)[8:110].mean(), 0.5)

        for i, sprite in enumerate(sprites[1:], 1):
            with self.subTest(frame=i):
                self.assertGreater(np.count_nonzero(sprite[36:88, :, 3] > 160), 140)
        self.assertGreater(np.count_nonzero(sprites[3][35:87, 94:159, 3] !=
                                            sprites[7][35:87, 94:159, 3]), 650)
        self.assertGreater(np.count_nonzero(sprites[2][57:97, 154:195, 3] !=
                                            sprites[8][57:97, 154:195, 3]), 150)
        bottoms = [np.where(sprite[:, 124:134, 3] > 128)[0].max() for sprite in sprites]
        self.assertLessEqual(max(bottoms) - min(bottoms), 2)

    def test_poison_drop_falls_while_frog_remains_visible(self):
        sprites = frames("poisonous")
        frog = [int(sprite[40:105, 75:155, 3].sum()) for sprite in sprites[1:]]
        self.assertGreater(min(frog), max(frog) * 0.9)
        drop = [int(sprite[105:129, 160:180, 3].sum()) for sprite in sprites]
        self.assertGreater(drop[7], drop[2] + 1000)
        self.assertLess(drop[12], drop[7] / 10)
        spot = [int(sprite[35, 115, 0]) for sprite in sprites]
        self.assertGreater(spot[0] - spot[8], 120)
        self.assertGreater(spot[15] - spot[8], 120)

    def test_fat_reserve_grows_only_the_belly(self):
        sprites = frames("fat")
        belly = [np.where(sprite[5:38, 30:42, 3] > 140)[0].min() for sprite in sprites]
        self.assertGreaterEqual(belly[0] - belly[-1], 6)
        self.assertTrue(np.all(np.diff(belly) <= 0))
        self.assertGreaterEqual(len(set(belly)), 6)
        for sprite in sprites:
            for region in (np.s_[:, :16], np.s_[:, 55:], np.s_[42:]):
                current, full = sprite[region], sprites[-1][region]
                np.testing.assert_allclose(current[..., 3], full[..., 3], rtol=0, atol=20)
        reference = np.asarray(relight(card_illustration("fat").resize((78, 70), Image.Resampling.LANCZOS)))
        np.testing.assert_allclose(sprites[-1][..., 3], reference[..., 3], rtol=0, atol=1)

    def test_mole_emerges_and_returns_to_hole(self):
        sprites = frames("burrowing")
        upper = [int(sprite[:30, :, 3].sum()) for sprite in sprites]
        self.assertEqual(upper[0], 0)
        self.assertGreater(upper[4], upper[0])
        self.assertGreater(upper[8], upper[4])
        self.assertEqual(upper[15], 0)
        self.assertGreater(np.count_nonzero(sprites[5] != sprites[6]), 100)

    def test_pirate_flies_off_with_food(self):
        sprites = frames("piracy")
        def center_y(sprite):
            alpha = sprite[:, :, 3].astype(float)
            return (alpha * np.arange(alpha.shape[0])[:, None]).sum() / alpha.sum()
        self.assertEqual(len(sprites), 24)
        self.assertLess(center_y(sprites[10]), center_y(sprites[4]))
        self.assertGreater(sprites[0][:, :, 3].sum(), 0)
        self.assertTrue(all(sprite[:, :, 3].sum() == 0 for sprite in sprites[15:]))

    def test_eye_blinks_without_shaking_the_iris(self):
        eye = frames("sharp-vision")
        # A lid crosses the opening; the upper and lower outer arcs don't collapse.
        for frame in range(8, 12):
            np.testing.assert_array_equal(eye[frame][29:38, 110:155, 3] > 150,
                                          eye[0][29:38, 110:155, 3] > 150)
            np.testing.assert_array_equal(eye[frame][93:102, 110:155, 3] > 150,
                                          eye[0][93:102, 110:155, 3] > 150)
        self.assertLess(eye[10][48:80, 107:154, 3].max(), 100)
        self.assertGreater(eye[8][68:90, 110:145, 3].max(), 180)
        self.assertGreater(eye[11][68:90, 110:145, 3].max(), 180)
        for sprite in eye[:8]:
            np.testing.assert_array_equal(sprite[47:87, 153:172, 3] > 150,
                                          eye[0][47:87, 153:172, 3] > 150)
        center = [np.where(sprite[53:73, 109:146, 3] > 200)[1].mean() for sprite in eye[:8]]
        self.assertGreater(max(center) - min(center), 16)
        self.assertLessEqual(np.max(np.abs(np.diff(center))), 8)

    def test_lizard_keeps_its_stump_and_pushes_off_planted_feet(self):
        lizard = frames("tail-loss")
        for i, x, y in ((0, 105, 81), (4, 125, 64), (8, 148, 44)):
            region = np.s_[y - 2:y + 6, x - 5:x + 9, 3]
            contact = lizard[i][region] > 140
            self.assertGreater(contact.sum(), 25)
            np.testing.assert_array_equal(contact, lizard[i + 1][region] > 140)
            self.assertFalse(np.array_equal(contact, lizard[i + 2][region] > 140))
        # The stump straightens along the body and then curls through the bottom to the left.
        left = [np.nonzero(sprite[:, :, 3] > 150)[1].min() - BODY_TRACK[i][0]
                for i, sprite in enumerate(lizard[:7])]
        self.assertEqual(left[0], 68)
        self.assertGreater(left[2], 60)
        self.assertLess(left[6], 36)
        for sprite in lizard[14:]:
            self.assertFalse(np.any(sprite[:70, :, 3] > 110))
        for sprite in lizard[4:]:
            np.testing.assert_array_equal(sprite[88:96, 115:122, 3] > 110,
                                          lizard[0][88:96, 115:122, 3] > 110)
        self.assertFalse(np.array_equal(lizard[2][72:, 140:], lizard[6][72:, 140:]))

    def test_camouflage_keeps_branch_and_cooperation_keeps_food(self):
        chameleon = frames("camouflage")
        self.assertGreater(chameleon[8][:, :, 3].sum(), 0)
        self.assertLess(chameleon[8][:, :, 3].sum(), chameleon[0][:, :, 3].sum() / 2)
        mice = frames("cooperation")
        food = [int(sprite[85:115, 90:160, 3].sum()) for sprite in mice]
        self.assertGreater(min(food), max(food) * 0.75)
        self.assertFalse(np.array_equal(mice[0], mice[1]))

    def test_cooperation_keeps_pile_and_hind_legs_still(self):
        from cooperation_artwork import components, parts
        mice = frames("cooperation")
        reference = illustration(ROOT / "assets" / "cards" / "cooperation-fat.png",
                                 (0, 200, 612, 516))
        reference = np.asarray(relight(reference.resize((250, 129), Image.Resampling.LANCZOS)))

        labels, boxes = components(reference[:, :, 3])
        found = parts(boxes)
        fixed = np.isin(labels, found["pile"] + found["legs"][0] + found["legs"][1])
        fixed &= reference[:, :, 3] == 255
        for sprite in mice:
            np.testing.assert_array_equal(sprite[fixed], reference[fixed])

        def top(sprite, left, right):
            return np.nonzero(sprite[:, left:right, 3].max(axis=1) > 200)[0].min()

        # Mice raise their muzzles and drop crumbs between them.
        self.assertLess(min(top(sprite, 100, 125) for sprite in mice),
                        top(mice[0], 100, 125) - 5)
        self.assertGreater(max(len(parts(components(sprite[:, :, 3])[1])["crumbs"])
                               for sprite in mice[1:]),
                           len(found["crumbs"]) + 3)

    def test_predator_closes_with_crossing_fangs_without_changing_width(self):
        predator = frames("predator")
        opened = predator[0][:, :, 3] > 170
        closed = predator[6][:, :, 3] > 170
        for sprite in predator:
            xs = np.where(sprite[:, :, 3] > 170)[1]
            self.assertEqual((xs.min(), xs.max()), (7, 56))
        # Identify the proximal edge of each set of small incisors in the open pose.
        roots = np.where(opened[:, 24:39])[0]
        travel = (int(roots.max()) - int(roots.min())) // 2
        self.assertEqual(int(roots.min()) + travel, int(roots.max()) - travel)
        upper = opened[:35, :]
        lower = opened[35:, :]
        for side in (slice(0, 23), slice(41, 65)):
            self.assertTrue(np.all(closed[travel:35 + travel, side][upper[:, side]]))
            self.assertTrue(np.all(closed[35 - travel:74 - travel, side][lower[:, side]]))
        self.assertEqual(opened[34:36, :].sum(), 0)
        for sprite in predator[5:8]:
            self.assertFalse((sprite[:, 24:39, 3] > 24).any())
        np.testing.assert_array_equal(predator[-1], predator[0])

    def test_mimicry_changes_species(self):
        mimic = frames("mimicry")
        self.assertFalse(np.array_equal(mimic[0], mimic[8]))
        self.assertFalse(np.array_equal(mimic[4], mimic[8]))

    def test_bones_disappear_in_place_without_rebuilding_mid_loop(self):
        skeleton = frames("scavenger")
        original = skeleton[0]
        visible = original[:, :, 3] > 0
        counts = []
        for sprite in skeleton:
            remaining = sprite[:, :, 3] > 0
            self.assertFalse(np.any(remaining & ~visible))
            # Bones only fade where they lie; the glow is relit around what is left.
            core = sprite[:, :, 3] > 200
            np.testing.assert_allclose(sprite[core][:, 3], original[core][:, 3], rtol=0, atol=8)
            counts.append(np.count_nonzero(remaining))
            visible = remaining
        self.assertGreaterEqual(len(set(counts)), 10)
        self.assertEqual(counts[-1], 0)
        np.testing.assert_allclose(skeleton[12][7:33, 155:183].astype(int),
                                   original[7:33, 155:183].astype(int), rtol=0, atol=1)

    def test_grass_is_trampled(self):
        grass = frames("grazing")
        self.assertLess(grass[4][70:85, 75:100, 3].sum(), grass[0][70:85, 75:100, 3].sum())
        self.assertLess(grass[7][70:85, 150:175, 3].sum(), grass[0][70:85, 150:175, 3].sum())
        ground = {np.nonzero((sprite[:, :, 3] > 150).any(axis=1))[0].max() for sprite in grass}
        self.assertEqual(len(ground), 1)
        # The bases of the blades move with the stomp instead of staying pasted on.
        self.assertTrue(any(not np.array_equal(sprite[95:, :, 3], grass[0][95:, :, 3])
                            for sprite in grass[1:]))

    def test_chameleon_turns_dashed_before_hiding(self):
        chameleon = frames("camouflage")
        body = np.s_[10:49, 74:145]
        solid = chameleon[0][body][:, :, 3].astype(int)
        dashed = chameleon[4][body][:, :, 3].astype(int)
        # Dashes only remove ink; the outline keeps its position and size.
        self.assertTrue((dashed <= solid + 1).all())
        self.assertGreater(((solid > 150) & (dashed < 40)).sum(), 50)
        self.assertGreater(((solid > 150) & (dashed > 150)).sum(), 50)


if __name__ == "__main__":
    unittest.main()
