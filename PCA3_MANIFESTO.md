# PCA³ for the Agentic Era

*Ren Wu*

**PCA³ — Performance-Conscious, Architecture-Aware, AI-Aligned**

让性能成为本能，让设计顺应架构，让系统契合智能。

**Performance-Conscious** 返璞归真，使性能重回设计的核心；  
**Architecture-Aware** 格物至善，让设计释放算力；  
**AI-Aligned** 知行合一，让算力真正转化为智能

Long before scaling laws entered the vocabulary of modern AI, a small community of computer chess researchers was learning how to turn more computation into stronger play. The chess clock gave them a hard deadline. Every improvement had to help the program find a better move in the time it had.

Teams pursued faster machines, made positions cheaper to represent and evaluate, and devised algorithms that spent more of the search on promising lines. They encoded chess knowledge in forms the machine could use at speed. In 1997, those lines of work came together in Deep Blue. IBM designed its custom chips, parallel system, and search software around the demands of chess. The machine defeated the reigning world champion, Garry Kasparov. [The Deep Blue team’s system paper](https://research.ibm.com/publications/deep-blue)

Modern AI has shown what becomes possible when we scale computation. Bigger systems give us more computing power, and efficient software lets us turn more of that power into useful intelligence. **The industry should pursue software efficiency with the same ambition it brings to scaling hardware.**

For decades, the software industry built layers of abstraction to make scarce programmer time go further. That was a reasonable trade when writing and maintaining software took so much human effort. The runtime costs still accumulate. A layer that makes code easier to write can introduce extra allocations, copies, and conversions every time it runs. Stack enough of those layers and even a simple task can become expensive.

Coding agents change what we can afford to build. They can write and revise implementations quickly enough to make specialization practical for more teams. They can also multiply inefficient designs just as quickly. **The opportunity is to use agents to build software that fits its workload and its hardware.** Give them the objective, the resource budget, and the tests up front. Then measure what the whole system costs to produce a useful result.

**PCA³ is my answer to that engineering challenge.** I gave it a name while writing *The AI Forge*, which I publish as Jianxian Wu. In the book, I look back on six decades of AI progress and ask what that history teaches us about building intelligent systems today. The three principles came together in a simple example. By rethinking the design of a Python Connect Four simulator, I achieved an estimated speedup of more than **30,000×**. [Connect Four benchmark](https://github.com/pca3press/ai_forge_binaries/blob/main/day_vs_century.md) · [Read the Volume II foreword](https://pca3press.com/vol2_foreword/) · [Buy Volume I on Amazon](https://www.amazon.com/dp/B0FBRV74G8)

- **Performance-Conscious.** Put performance in the design brief. Define useful work, correctness, and the constraints that matter. Measure the full cost of delivering the result.
- **Architecture-Aware.** Shape the algorithm, representation, layout, and scheduling around how the machine computes and moves data. Use abstractions that earn their keep.
- **AI-Aligned.** Direct computation toward useful intelligence. Spend more where it produces a better verified result in search, learning, reasoning, or decisions. Cut work that adds little to that result.

pca3-q36-353 puts this approach to work on Apple Silicon. Its bounded expert cache lets it run the pinned 20.4 GB Qwen3.6 model on an M4 with 16 GiB of unified memory. The source shows how the design fits the machine, and the benchmark lets readers measure the result for themselves. [M4 benchmark](benchmarks/m4/README.md)
