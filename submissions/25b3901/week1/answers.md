# Week 1 — Written Answers
Ayush Pati (25B3901)

## (a) Your 1×N array takes more than N cycles to produce one dot product. Where do the extra cycles go, and what are they called?

For N = 4 it requires 4 cycles (0 to 3). All the PE store their psum_out, so the running tally can only be incremented by one PE per cycle. in my trace.txt it goes 5 -> 17 -> 38 -> 70 down the diagonal. 70 only leaves PE 3 at the end of cycle 3. The fill is the extra cycles : PEs further down the chain are idle waiting for the total to reach them , and the ones it has already passed are idle after it ( the drain ) . The utilization is 25% as only 4 out of the 16 PE-cycles do a real MAC. But the registers are worth it: the critical path is N times faster, being one MAC instead of N.

## (b) If you fed a second dot product in immediately after the first (same weights, new activations), how many additional cycles would it take? Why is that number not N again?

1 more cycle only. The second vector comes in one cycle later than the first, so it rides a parallel diagonal one PE behind, using PEs that would be idle during the first one's drain. Running [5, 6, 7, 8] then [1, 1, 1, 1] on my array 70 leaves on cycle 3 and 10 on cycle 4 5 cycles total not 8 Fill and drain are paid once, and after the array is full one result leaves every cycle, so M vectors take N+M-1. Utilization increases from 4/16 = 25% to 8/20 = 40%.
## (c) The weight never moves. Name one thing that makes easy and one thing it makes hard.

Easy: read each weight from memory once and reuse for each vector that streams past. No weight traffic at all during the run and the PE needs no addressing, just multiply, add and pass on.
Hard: changing weights (next layer or next tile) means reloading every PE and the array can't do useful work on the old weights while this is happening. In TPU v1 this is 256 cycles for a 256x256 tile, which is why it double-buffers weights. In my Week 1 code it is free, but in Week 2 it will take real cycles. If only a few vectors go through, that load cost is not amortized over enough work.