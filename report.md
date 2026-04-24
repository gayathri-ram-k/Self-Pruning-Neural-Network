# Self-Pruning Neural Network

## Why L1 on Gates Encourages Sparsity

To make the network prune itself, I added an L1 penalty on the gate values. Since the gates are passed through a sigmoid, their values stay between 0 and 1. The L1 term encourages many of these values to become very small. When a gate value goes close to zero, the corresponding weight becomes inactive, which effectively removes that connection from the network.



## Results

| Lambda | Test Accuracy (%) | Sparsity Level (%) |
| ------ | ----------------- | ------------------ |
| 0.001  | 32.56             | 42.68              |
| 0.01   | 32.81             | 49.10              |
| 0.05   | 31.82             | 62.49              |



## Analysis

From the results, it is clear that increasing λ increases sparsity. With a higher λ, more gates are pushed closer to zero, so more connections get pruned. At the same time, the accuracy drops slightly, but not drastically. This shows that the model is able to remove less important weights while still keeping the important ones.



## Gate Distribution

The histogram shows that a large number of gate values are very close to zero, which means many weights have been pruned. At the same time, there are still values spread out away from zero, representing the important connections that the model kept.



## Gate Distribution Plot

![Gate Distribution](gate_distribution.png)

## Conclusion

Overall, the model is able to learn which connections are not useful and remove them during training itself. The approach works well and shows a good balance between reducing the number of active weights and maintaining reasonable accuracy.
