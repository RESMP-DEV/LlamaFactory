<!-- openrabbit:review-template v1 -->
# Review rules for RESMP-DEV/LlamaFactory

## What matters

- Review RESMP-DEV/LlamaFactory as the source of truth for unified efficient fine-tuning of 100+ LLMs and VLMs.
- Keep changes scoped; flag broad refactors when a smaller explicit fix would preserve behavior and make risk easier to verify.
- Preserve model architecture, tokenizer or processor behavior, tensor shapes, dtype and device placement, checkpoint compatibility, and reproducible seed/config propagation.
- Training, quantization, and evaluation changes need matched controls and task-relevant quality evidence; loss alone does not establish parity.

## Blocking

- A change that alters model, tokenizer, tensor, dtype, device, checkpoint, or seed behavior without a focused test of the observable result and a material failure or edge case.
- A change to a CLI, configuration, checkpoint, or protocol surface that does not preserve backward compatibility or add explicit migration coverage in the same pull request.

## Accepted

- Do not flag formatting-only differences already owned by tooling, personal style preferences, generated-file churn without a concrete consequence, or speculative performance concerns without a hot path and mechanism.

## Severity calibration

- **critical:** Data loss, a credential or private data leaking, a guard bypassed.
- **high:** A contract the repository depends on is broken.
- **medium:** A real gap that does not break the contract: a missing test, a missing co-change.
- **low:** Clarity and maintainability with no behavioral defect.

## Verification

- No verification command is named in the repository sources; the PR body must identify the checked-in script or test that exercised the change and report its exit code.
- New or changed behavior adds a focused test that asserts the observable result and at least one material failure or edge case.
