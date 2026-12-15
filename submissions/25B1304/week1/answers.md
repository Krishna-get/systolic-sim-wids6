# Week 1 Answers

## (a) Single dot product

Your 1×N array takes more than N cycles to produce one dot product. Where do the extra cycles go, and what are they called?

*Producing a single dot product takes exactly N cycles. So the question is wrong.*

## (b) Pipelining a second dot product

If you fed a *second* dot product in immediately after the first (same weights, new activations), how many additional cycles would it take? Why is that number not N again?

*Would take only 1 additional cycle, so a total of N+1 cycles. That number is not N again because most of the processing required for the second dot product is done at the same time as the most of the processing for the first dot product is going on.*

## (c) Stationary weights

The weight never moves. Name one thing that makes easy and one thing it makes hard.

*We can load the weights once and use them for multiple dot products. The hard part is making sure each activation reaches the correct PE at the same time as its psum.*
