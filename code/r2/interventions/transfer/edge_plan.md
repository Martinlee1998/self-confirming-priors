# Does the planting-to-wood edge change coverage through the second request?

An earlier test of request two on 42911000–42911063 identified a
specific ranking feature: 15 of the 16 learned ES graphs added a gate
from planting to gathering wood. A mask rescore alone tells us what would
be requested, not where that trajectory would end. This follow-up isolates
the ranking feature on 64 unused maps before testing any of the new arms.

Use 43011000–43011063, all 16 frozen graph pairs and each of the eight
independent recipient policies (42110005–42110012) at 20,000 updates.
Keep eligibility at E throughout, including the ordinary fallback. No
controller or graph updates. Reuse the source stream tape, width 32,
action budget 1,024, window 192 and request cap 24. Count requests from
one, regardless of whether the preceding goal was hit. Never force a goal.
Retain episodes that end before request two and graphs that lack the edge.

At request two, cross restoring the learned planting-to-wood gate (W) and
restoring the remaining disputed additions (O) to the reset ranking R.
A graph with no such added gate is unchanged under W. Ranks on every
other request use R. The four cells are R, W, O and E, where E includes
both W and O. A fifth arm A uses E for ranking throughout.

Primary: W minus R in total distinct achievements per episode, averaged
over all 64 maps and all 16 graph pairs within recipient. Report all eight
effects, the average, and a descriptive percentile interval (100,000
whole-recipient resamples with replacement, default_rng(20270102), linear
2.5% and 97.5% quantiles). The graphs and maps are fixed. Also report
E minus O, O minus R, E minus W, the interaction, E minus R, A minus R
and A minus E. Report planting requests at the second decision, all
per-goal hits and coverage excluding planting, without selecting episodes
where the second request differed. The single edge refers to a ranking
change at one request, not an eligibility edit or a physical prerequisite.
