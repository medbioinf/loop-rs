# Local Outlier Probability (LoOP)

Based on the work of:
> Kriegel, H.-P.; Kröger, P.; Schubert, E. & Zimek, A. (2009),   
> LoOP: local outlier probabilities.,   
> in David Wai-Lok Cheung; Il-Yeol Song; Wesley W. Chu; Xiaohua Hu & Jimmy Lin, ed.,   
> 'CIKM' , ACM, , pp. 1649-1652 .  

The neighbour lists are stored as `u32` indices, or `u64` above 4,294,967,295 points; the search chooses automatically to save memory if possible

## Features
* `rayon`: Enables parallel computation of some steps using the current Rayon thread pool. Pulls in `rayon`  dependency
* `kdtree`: Adds a slower, more memory hungry KDTree implementation which features a easier way of testing custom distance functions. Pulls in `kdtree`  dependency
