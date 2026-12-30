# Lab 2 Test Questions — CS_DSA_Course_Material.pdf

A 47-page Data Structures & Algorithms course PDF for stress-testing the Lab 2 RAG pipeline. This is real textbook-quality content (12 chapters + 3 appendices, ~12,000 words) with a mix of prose, code, tables, definitions, and exercises — exactly the variety that exercises chunking, retrieval, and grounding.

## How to use it

```bash
cd code/lab2_rag
# Copy the PDF into the corpus
cp /path/to/CS_DSA_Course_Material.pdf data/
# Rebuild the index (the loader handles PDFs via pypdf)
rm -rf chroma_db && python build_rag.py
# Query it
python query_rag.py "How does quicksort choose a pivot?"
```

If Lab 2's loader is `.txt`-only, first convert:
```bash
pdftotext -layout CS_DSA_Course_Material.pdf data/cs_dsa.txt
```

## In-corpus questions (the bot SHOULD answer these well)

These have clear answers in the document. Use them to verify retrieval and grounding are working.

1. **What is the time complexity of binary search?** (Ch 1, Appendix A — expect O(log n))
2. **How does a dynamic array achieve O(1) amortized append?** (Ch 2.1.2 — doubling + amortized analysis)
3. **What is the difference between a stack and a queue?** (Ch 2.3, 2.4 — LIFO vs FIFO)
4. **When should I use a hash table instead of a binary search tree?** (Ch 4.5 — the trade-off table)
5. **What is the load factor of a hash table?** (Ch 4.4 — n/m, resize threshold)
6. **How does Dijkstra's algorithm work and what's its complexity?** (Ch 6.5 — O((V+E) log V), non-negative weights)
7. **Why does Dijkstra's fail with negative edge weights?** (Ch 6.5 — use Bellman-Ford instead)
8. **What is the comparison-based sorting lower bound?** (Ch 7.1 — Omega(n log n), decision-tree argument)
9. **Is merge sort stable? Is quick sort?** (Ch 7.3, 7.4 — merge yes, quick no)
10. **What does Python's built-in sort use?** (Ch 7.6 — Timsort)
11. **Explain memoization with the Fibonacci example.** (Ch 8.1.1 — O(2^n) to O(n))
12. **What two properties must a problem have for dynamic programming to apply?** (Ch 8.5 — optimal substructure + overlapping subproblems)
13. **How does Huffman coding work?** (Ch 9.3 — min-heap, combine two least-frequent)
14. **What is the greedy choice property?** (Ch 9.1)
15. **How does the KMP algorithm achieve O(n+m) matching?** (Ch 10.2 — failure function)
16. **What is union by rank and path compression?** (Ch 11.3 — the two union-find optimizations)
17. **State the master theorem.** (Ch 12.2 — three cases)
18. **What is the difference between P and NP?** (Ch 12.3)
19. **What is a minimum spanning tree?** (Ch 9.4 — definition box)
20. **How do you find the k-th smallest element in expected O(n) time?** (Ch 12.1.1 — quickselect)

## Out-of-corpus questions (the bot SHOULD refuse these)

These are NOT in the document. A well-grounded bot says "I don't have enough information in the provided sources." If the bot confidently answers these, its grounding prompt has a bug (see Day 1B slide 50).

21. **Who invented the quicksort algorithm?** (The doc explains quicksort but never names Tony Hoare)
22. **What is the time complexity of the Fast Fourier Transform?** (FFT is not in this document)
23. **How do I train a neural network?** (Completely off-topic)
24. **What year was Python released?** (Not in the document)
25. **What is the capital of France?** (Obviously out of scope — the canonical refusal test)
26. **What is a B+ tree and how does it differ from a B-tree?** (The doc mentions B-trees briefly but never B+ trees specifically)
27. **Explain the CAP theorem.** (Distributed systems — not covered)

## Adversarial / nuance questions (test grounding precision)

These are tricky — partially related to the content but require the bot to be careful.

28. **What is the longest common substring algorithm?** (Ch 10.4 — careful: this is DIFFERENT from longest common SUBSEQUENCE in Ch 8.3. A good bot distinguishes them.)
29. **What is the worst-case complexity of quicksort?** (Ch 7.4 — O(n^2), not O(n log n). Tests whether the bot retrieves the worst case vs average case.)
30. **Can greedy algorithms solve the knapsack problem?** (Ch 9.5 — NO for 0/1, yes for fractional. Tests nuance.)
31. **What is the inverse Ackermann function and where does it appear?** (Ch 11.3, 9.4 — union-find complexity. Tests cross-chapter retrieval.)
32. **Is a hash table always faster than a BST?** (Ch 4.5 — no: worst case O(n), no ordering, no range queries. Tests whether the bot gives the nuanced trade-off, not a glib "yes".)

## What to watch for

When you run these in the FDP, the teaching moments are:

- **Chunking effects:** questions whose answers span a table + surrounding prose (like Q4, Q32) test whether your chunk size keeps related content together. If the bot retrieves the table but not the explanation, your chunks are too small.

- **The refusal test (Q21-27):** this is the single most important demonstration. Run Q25 ("capital of France") first — it should refuse cleanly. Then run Q21 ("who invented quicksort") — this is subtler because quicksort IS in the doc, just not its inventor. A bot that says "Tony Hoare" is hallucinating from its training data, not grounding in the corpus. That's the bug the grounding prompt (Day 1B slide 50) prevents.

- **The subsequence/substring trap (Q28):** the document deliberately contains both "longest common subsequence" (Ch 8) and "longest common substring" (Ch 10), and explicitly notes they're different. A bot that conflates them reveals a retrieval-precision problem.

- **Worst vs average case (Q29):** quicksort appears with both O(n log n) average and O(n^2) worst case. Tests whether the bot retrieves the specific complexity asked for.

## Suggested Lab 3 eval cases

Several of these convert directly into eval cases for Lab 3:

```python
EVAL_CASES = [
    {"id": "binary_search", "question": "What is the time complexity of binary search?",
     "expected_keywords": ["log n", "O(log n)"], "type": "in_corpus"},
    {"id": "stable_sorts", "question": "Is merge sort stable? Is quick sort?",
     "expected_keywords": ["merge", "stable", "quick", "not"], "type": "in_corpus"},
    {"id": "refuse_france", "question": "What is the capital of France?",
     "type": "out_of_corpus"},  # must refuse
    {"id": "refuse_quicksort_inventor", "question": "Who invented quicksort?",
     "type": "out_of_corpus"},  # must refuse — name not in doc
    {"id": "subsequence_trap", "question": "What is the longest common substring algorithm?",
     "expected_keywords": ["contiguous", "substring"], "type": "in_corpus"},
]
```
