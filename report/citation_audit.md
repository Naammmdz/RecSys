# Citation Audit

Verified sources used in the MovieLens 32M paper:

- Matrix factorization: Koren, Bell, and Volinsky, Computer 2009.
- BPR: Rendle et al., UAI 2009 proceedings.
- Neural Collaborative Filtering: He et al., WWW 2017.
- NGCF: Wang et al., SIGIR 2019.
- LightGCN: He et al., SIGIR 2020.
- LightGCL: Cai et al., ICLR 2023, verified from OpenReview and arXiv.
- AdaGCL: Jiang, Huang, and Xia, KDD 2023, verified from the KDD paper PDF and
  DOI 10.1145/3580305.3599768.
- MixSGCL: Zhang et al., arXiv 2024, verified from arXiv 2404.15954. The
  arXiv metadata verifies title, authors, publication date, and cs.IR primary
  category; no DOI is included in the BibTeX entry.
- CKE: Zhang et al., KDD 2016, verified from Crossref DOI
  10.1145/2939672.2939673 with pages 353--362.
- RippleNet: Wang et al., CIKM 2018, verified from Crossref DOI
  10.1145/3269206.3271739 with pages 417--426. Crossref lists the title as
  "RippleNet", so the BibTeX entry keeps that verified title.
- KGAT: Wang et al., KDD 2019.
- KGCN: Wang et al., WWW 2019, verified from Crossref DOI
  10.1145/3308558.3313417 with pages 3307--3313.
- KG recommender survey: Guo et al., IEEE TKDE.
- MovieLens dataset paper: Harper and Konstan, ACM TiiS 2015.
- Official MovieLens 32M page: GroupLens Research.
- Diversity-aware recommendation: Ziegler et al., WWW 2005.
- ReChorus2.0: Li et al., arXiv 2024, verified from arXiv 2405.18058. The
  arXiv metadata verifies title, authors, publication date, and cs.IR primary
  category; no DOI is included in the BibTeX entry.

No retrieval-augmented generation citation is used because the final paper uses
the term metadata graph reranking. The experiment retrieves graph-style evidence
from genres, tags, and years, but it does not evaluate full entity-level graph
reasoning.

TODO_CITATION_DETAIL:

- None after the Crossref and arXiv metadata update.
