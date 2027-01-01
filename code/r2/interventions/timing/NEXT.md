# One decision after a successful challenge

The sequential cap experiment showed that after obtaining B under a
challenge against C, PPO rarely asked for C next under immediate ES.
Changing a cap for all 40 worlds also changes later graphs and pair
memories. This follow-up tests the next decision alone.

Use the four PPO fits, then the four new imitation fits, both streams
301 and 302, all 40 P2 acquisition entries of ES and G. In each world
use the original graph, memories, map, actions' uniforms, ordinary
choices' uniforms and tie draws. Reproduce the original controller
trajectory. When a challenge requests B against C and obtains B within
that request, with C still unfinished, use one ordinary draw on the very
next request, then restore the original rule. Do not force C. The two
policies must have exactly the same actions and requests up to that
decision. Untriggered worlds must be identical. No modified history is
carried to the next world.

Primary: paired change in the number of worlds per 40 with B before C
for PPO on the ES histories. Report gains, losses, number reached and
number whose next target changed. Give a within-trigger breakdown using
the common pre-intervention history. Repeat for G and for the separate
imitation family. Average equally over two streams per fit, then over
fits. Use the same descriptive fit resampling interval as in PLAN.md.
Keep zero-effect worlds and negative differences. These are within-world
effects, not estimated probabilities of graph repair.
