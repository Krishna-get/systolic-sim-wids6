1)  I dont understand why it takes more than N cycles to compute the dot product. An ideal systolic array with all the weights assigned to the pes takes exactly N      cycles to compute the dot product. If we consider that assigning the weights also consume some clock cycles, only then it will exceed N clk cycles.


2) The second dot product doesn't wait for the first one to finish. As soon as one pe completes its work related to the first dot product, it is fed with the activation of 2nd vector. So instead of taking another N cycles, it just takes 1 cycle. for example, after the first tick, as soon as pe0 is free from the activation from vec1, we feed it with the activation of vec2 instead of waiting for the whole dot product to be computed. This is called pipelining.


3) Weight stationary
   easy : We dont need to feed the pes with weights everytime, which reduces a lot of energy and time.
   difficult : We need alot of time to change the weight of pes. If the no.of dot products computed is less, then storing the weights in PE out weighs the computation that is performed.