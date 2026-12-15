
import torch

CONFIDENCE_THRESHOLD = 0.45


def predict_plant(model, image_tensor, class_names, top_k=5):
    device = next(model.parameters()).device

    image_tensor = image_tensor.to(device)

    model.eval()

    with torch.no_grad():
        output = model(image_tensor)

        if output.shape[1] != len(class_names):
            raise ValueError(
                f"Model output classes ({output.shape[1]}) do not match "
                f"class_names length ({len(class_names)})"
            )

        probabilities = torch.softmax(output.float(), dim=1)

        k = max(1, min(int(top_k), len(class_names)))
        top_probs, top_indices = torch.topk(probabilities, k, dim=1)

    top_predictions = [
        {
            "plant_name": class_names[idx.item()],
            "confidence": round(prob.item() * 100, 2),
        }
        for prob, idx in zip(top_probs[0], top_indices[0])
    ]

    top_prob_ratio = top_probs[0][0].item()

    return {
        "plant_name": top_predictions[0]["plant_name"],
        "confidence": top_predictions[0]["confidence"],
        "is_uncertain": top_prob_ratio < CONFIDENCE_THRESHOLD,
        "confidence_threshold": round(CONFIDENCE_THRESHOLD * 100, 2),
        "top_predictions": top_predictions,
    }
