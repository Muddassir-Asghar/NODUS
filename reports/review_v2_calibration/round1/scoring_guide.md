# Scoring guide for the human review

## Readability

How easily a maintainer who has never seen this code understands what it does.

* 1: very hard to follow. I had to trace it line by line and still am not sure what it does.
* 2: hard. Deep nesting, misleading or meaningless names, or logic scattered over helpers that I have to jump between.
* 3: understandable with effort. Some long blocks, a few unclear names, or one confusing step.
* 4: clear. Good names and an obvious flow; one small thing could be clearer.
* 5: very clear. I understood it on the first read; nothing to improve.

## Design

How well the code is structured: one job per function or class, little duplication, sensible parameters, data used where it lives.

* 1: badly structured. Several serious smells: a very long method doing many jobs, many parameters, duplication, or a class reaching into another class's data.
* 2: poor. Two or more clear smells, or a split that only moves code around: helpers that are called once and pass the same long list of parameters through.
* 3: acceptable. One clear smell remains (e.g. a long method, a long parameter list or feature envy), the rest is fine.
* 4: good. Responsibilities are clear; at most a minor issue.
* 5: very good. Each part has one clear job, no duplication, parameters grouped sensibly; I would not change the structure.

## Behaviour obviously the same (one score for the pair)

Judged by reading only; you do not run anything.

* 1: clearly different. I can name an input for which the two versions give a different result, error or side effect.
* 2: probably different. Something changed that can change behaviour, e.g. a default value, the order of side effects, an exception type, a condition, or what is returned on an edge case.
* 3: cannot tell without running it. The change is too large or too indirect to check by reading.
* 4: the same as far as I checked. One spot I did not fully verify.
* 5: certainly the same. A pure restructuring: every path does the same thing in both versions.

## Rules

* Score each version on its own against the anchors above, not relative to the other version. Two versions get the same score only when they really match the same anchor.
* Use the whole scale. A 1 or a 5 is fine when the anchor fits.
* More helpers or more lines do not by themselves mean a better design; neither does less code.
* Do not try to guess which version is the original or which method produced a change.
* Behaviour: 5 means you are sure. If you are not sure, it is 4 or lower.
