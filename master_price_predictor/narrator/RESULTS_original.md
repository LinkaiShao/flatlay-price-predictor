# Results on 50 team-model receipts

The three-step narrator produced 50 explanations that matched the team predictor's receipt to the cent. In the one-step comparison, 14 explanations contained a dollar amount absent from the receipt, and 18 omitted the point prediction. These counts can overlap.

| Notes with the issue | Three-step | One-step |
|---|---:|---:|
| At least one dollar amount absent from the receipt | 0/50 | 14/50 |
| Exact point prediction missing | 0/50 | 18/50 |
| Category median amount missing | 0/50 | 42/50 |
| At least one nonzero factor amount missing | 0/50 | 42/50 |

Both arms used SmolVLM-256M-Instruct on the same photo view and had access to the same pricing facts during composition. The three-step arm constrained the final text to verified sentences. Its agreement with the receipt measures the reliability of that system, including its constraints. The one-step arm generated free prose. Its value-presence screens can miss amounts assigned to the wrong role. For example, the one-step note for r01 called the $373.67 point prediction an 80% range. The receipt's interval was $301.40 to $450.10.

## Sensitivity and fabricated claims

For each of the 50 items, the benchmark kept the image description fixed and changed the receipt to move the estimate across the category median. All 50 original notes failed verification against the changed receipt. All 50 regenerated notes passed and stated the new direction. On the 35 receipts with a measurable logo effect, the changed receipt also reversed the masking effect. In the original receipts, masking increased 17 estimates and decreased 18. The other 15 had no recorded edit.

The verifier rejected all 485 deliberately corrupted notes, including all 50 appended cashmere claims, all 50 appended pure-silk claims, and all 35 reversed logo effects. Neither arm triggered the automated fiber-mention screen on its natural outputs. The injected fiber results demonstrate rejection of those claims rather than a measured reduction in naturally occurring fiber errors.

## Visual interpretation

The image-only pass proposed sleeves for 17 pants or shorts. A category check added after inspecting these cases suppressed those claims before publication. The resulting notes retained at least one appearance detail for 42/50 items. They mentioned cut on 31, hardware on 20, surface on 5, and tailoring on 1. Counts overlap. Eight notes abstained from a visual description. Independent annotations of the surviving details are unavailable.

The sample comprises ten items each for dresses, jackets, pants, shirts, and shorts, with 25 supplied-brand and 25 photo-only predictions. All 50 photos were in the pricing model's training set. The results evaluate explanations of supplied predictions. They do not establish price accuracy, calibration, material identification or generalization to unfamiliar brands. The intended 200-item experiment still needs 150 additional genuine receipts from this predictor.

## Reader pilot

The eight-item form withholds the category verdict, prices and masking comparison. Factor direction and ordering remain visible. Human comprehension requires returned reader responses. Keep the facilitator key separate when distributing the form.
