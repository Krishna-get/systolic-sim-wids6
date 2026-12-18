# Week 1 — Written Answers

Trace referred to below: `trace.txt` (4 PEs, w = [1, 2, 3, 4], x = [5, 6, 7, 8]).

## (a) One dot product needs only N MACs and the array has N PEs, yet it takes N cycles, not 1. Where do the extra cycles go, and what are they called?

It takes 4 cycles i.e. cycle 0-3.the partial sum can only move one PE per cycle, so in my trace. it goes 5 -> 17 -> 38 -> 70, and only 70 comes out of PE 3 at cycle 3. While one PE is working, the other PEs are waiting with their weight, doing nothing. This waiting is the latency / fill of the array.

## (b) If a second dot product is fed in immediately after the first (same weights, new activations), how many additional cycles does it take? Why is that number not N again?

It takes 1 extra cycle. the second vector does not wait for the first one to finish, as for every cycle, both partial sums move forward one PE, so the second one is always one PR behind the first. In my worksheet (Exercise 3), 70 comes out at cycle 3 and 10 comes out at cycle 4, so the whole thing takes 5 cycles = N + M -1

## (c) The weight never moves. Name one thing that makes easy and one thing it makes hard.

Easy :- The weights are loaded only once and then reused for every vector that comes through, so we dont have to fetch them from memory again and again.
Hard :- Each PE only multiplies and add with its fixed weight, so changing the input vectors still uses the same weights. If we want different results, we have to change the weight on every PE. which means reloading the whole array which takes time
