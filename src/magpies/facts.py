"""Magpie facts, shown by the command line."""

import random

FACTS = (
    "The Eurasian magpie's scientific name is simply Pica pica.",
    "Magpies belong to the crow family, together with ravens, jays and jackdaws.",
    "In a 2008 study, magpies recognised themselves in a mirror.",
    "About half of a magpie's length is its tail.",
    "Seen up close, a magpie's black feathers shine blue, green and purple.",
    "Magpies often build a roof of thorny twigs over their nest.",
    "Magpies line their nests with mud and soft plant material.",
    "A 2014 study found that magpies avoid shiny objects rather than steal them.",
    'An old English rhyme counts magpies: "One for sorrow, two for joy".',
    "In Korea, the call of a magpie is said to announce good news or a welcome guest.",
    "In a Chinese legend, magpies form a bridge once a year to reunite two lovers.",
    'Magpies were once just called "pies". "Mag" is short for Margaret.',
    'The word "pied", for a patchy pattern, goes back to the magpie\'s plumage.',
    'Rossini\'s opera "La gazza ladra" (1817) is about a thieving magpie.',
    'Claude Monet painted "The Magpie", a snow scene, in the winter of 1868-69.',
    "The Australian magpie is not a crow: settlers named it for its similar look.",
    "Australian magpies are known for swooping at people who come near their nests.",
    "Magpies hide food in many small stores and come back for it later.",
    "Magpies eat almost anything: insects, seeds, fruit, eggs and carrion.",
    "The yellow-billed magpie lives only in California.",
    "Black-billed magpies pick ticks off the backs of deer and elk.",
    "Captive magpies can learn to imitate human speech.",
)


def random_fact() -> str:
    return f"Did you know? {random.choice(FACTS)}"
