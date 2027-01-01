# Does the effect of a learned request graph depend on who acts on it?

Fixed before the new fits or their evaluation, 1 January 2027. Earlier
controllers both acquired and used each graph in the omitted-stone study.
They may exploit the product of their own exploration in a way other policies
cannot. Freeze all 16 ES graphs from that study (Pro 2, fits 42110001–4,
streams 0–3), and their same reset counterparts as in the opening-switch test.
Keep original scores for comparison. No updating during deployment.

## New actors and endpoints
Train eight fresh initializations 42110005 through 42110012 on the identical
expanded corpus (5,888 scheduled teacher starts, 5,882 with actions).
Match the historical recipe: positive-map uniform; eight independent cyclic
sequences of 32 real steps per update; reset at wraps and chunk starts;
Adam 0.00025; gradient norm cap 1. Use 4,000 and 20,000 updates on the
same path with uninterrupted optimizer state. All eight paths enter both
panels. Do not tune or select controllers or restart optimization on evidence.
The replicates represent new training draws on one corpus.

Deploy each policy on each of the 16 frozen graph pairs. Use 64 held-out
maps 42811000–42811063, the source acquisition stream's random tape, and
the same paired random draws in each arm. Retain all maps. Use 1,024 total
actions, 192 per request, at most 24 requests and fixed width 32. No
training or acquisition on these maps. Use all four eligibility × ranking
combinations of the channels protocol plus uniform selection from E and R
separately. Within a fit and stream, identical histories see the same draws
across graph donors. Match the 4,000 and 20,000 stages on the same maps.

Primary: coverage difference EE minus RR under one-step lookahead at
20,000 updates (learned ES vs resetting its empirically contradicted new
edges only). Secondary: compare with the effect of that same change under
uniform selection, decompose into eligibility, ranking and interaction,
and compare the two training stages within fit. Include placement and
sapling opening counts. This tests portability to independent policies,
not whether these policies would learn the same graph.

Average maps, streams and source fits equally within each recipient fit.
Show recipient effects and summarize differences across all eight
recipients using 100,000 ordered whole-fit bootstrap resamples (NumPy
default_rng 20270101, linear percentiles). Report results conditional on
the frozen graph bank and maps. Report source fit means separately.
Do not multiply sample size by the number of donated graphs or test maps,
or pool these estimates with the same-actor panels. No partial results
stand in for a completed crossing.
