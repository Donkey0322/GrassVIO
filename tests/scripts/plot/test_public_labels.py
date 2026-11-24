# Matplotlib stubs leave artist methods partially unknown.
# pyright: reportUnknownMemberType=false
"""Public figure text uses method roles and keeps search ids out of the frame."""

from __future__ import annotations

import unittest

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scripts.plot.display_labels import public_label, require_public, visible_text


class PublicLabelTests(unittest.TestCase):
    def test_roles_do_not_name_the_search(self) -> None:
        for role in ("ground-truth", "unfiltered", "searched", "frozen", "guard", "operating"):
            self.assertNotIn("sobol", public_label(role).lower())

    def test_a_figure_title_rejects_an_internal_id(self) -> None:
        figure, axis = plt.subplots()
        axis.set_title("operating sobol-0218")
        with self.assertRaises(ValueError):
            require_public(figure)
        plt.close(figure)

    def test_public_titles_are_collected_from_the_figure(self) -> None:
        figure, axis = plt.subplots()
        axis.set_title(public_label("searched"))
        axis.plot([0, 1], [0, 1], label=public_label("unfiltered"))
        axis.legend()
        texts = visible_text(figure)
        require_public(figure)
        self.assertIn(public_label("searched"), texts)
        self.assertTrue(all("sobol" not in text.lower() for text in texts))
        plt.close(figure)


if __name__ == "__main__":
    unittest.main()
