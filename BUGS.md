## Files Modified and Fixes Applied (Continued)

### 3. `exp/part_004_model_data.py`
- **Line 269-271**: Changed `x.add_(self.position_embedding_weight[:time])` to `x = x + self.position_embedding_weight[:time]` (out-of-place addition).

### 4. `exp/part_003_model.py`
- **Line 837**: Changed `weighted_sum.add_(residual)` to `weighted_sum = weighted_sum + residual` (out-of-place addition).
- **Line 1105**: Changed `expert_outputs.add_(x.unsqueeze(-2))` to `expert_outputs = expert_outputs + x.unsqueeze(-2)` (out-of-place addition).

### 5. `exp/part_013_evaluation.py`
- **Line 534-536**: Changed `total.add_(token_losses.to(torch.float64).sum())` to `total = total + token_losses.to(torch.float64).sum()` (out-of-place addition).

### 6. `exp/part_014_ngram.py`
- **Line 127-129**: Changed `total_nll.add_(token_nll.to(torch.float64).sum())` to `total_nll = total_nll + token_nll.to(torch.float64).sum()` (out-of-place addition).