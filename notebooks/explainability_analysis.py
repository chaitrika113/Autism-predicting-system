import cv2
import numpy as np
import os
from colorama import Fore, Style, init
import matplotlib.pyplot as plt

# Initialize colorama (for colorful console output)
init(autoreset=True)

def explain_gradcam(image_path, show_visual=True):
    """
    Analyzes a Grad-CAM heatmap and provides a professional,
    human-readable explanation of focus behavior.
    """

    if not os.path.exists(image_path):
        print(Fore.RED + "❌ Error: Image not found.")
        return None

    # Read heatmap in grayscale
    heatmap = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if heatmap is None:
        print(Fore.RED + "❌ Error: Unable to read the image.")
        return None

    # Normalize heatmap (0–1 scale)
    heatmap_norm = heatmap / 255.0

    # Compute key visual metrics
    focus_ratio = np.mean(heatmap_norm > 0.6)       # high-activation area
    avg_intensity = np.mean(heatmap_norm)           # brightness level
    dispersion = np.std(heatmap_norm)               # variance measure
    entropy = -np.sum((heatmap_norm * np.log2(heatmap_norm + 1e-9)))  # randomness measure

    # Determine qualitative explanation
    if focus_ratio > 0.5 and dispersion < 0.08:
        explanation = "Highly concentrated visual focus — indicates typical, goal-directed attention."
        category = "Non-ASD-like pattern"
        confidence = "High"
    elif focus_ratio < 0.25 and dispersion > 0.12:
        explanation = "Scattered attention with low focus regions — indicative of ASD-like visual behavior."
        category = "ASD-like pattern"
        confidence = "High"
    elif 0.25 <= focus_ratio <= 0.5:
        explanation = "Moderately distributed attention — mixed visual engagement."
        category = "Borderline or intermediate pattern"
        confidence = "Medium"
    else:
        explanation = "Unclear focus distribution — could be due to noise or low activation."
        category = "Uncertain"
        confidence = "Low"

    # Print a clean, color-coded report
    print(f"\n{Fore.CYAN}🧠 GRAD-CAM EXPLAINABILITY REPORT")
    print(Fore.WHITE + "-" * 55)
    print(f"{Fore.YELLOW}Image Path     : {Style.RESET_ALL}{image_path}")
    print(f"{Fore.GREEN}Focus Ratio    : {focus_ratio:.3f}")
    print(f"{Fore.GREEN}Avg Intensity  : {avg_intensity:.3f}")
    print(f"{Fore.GREEN}Dispersion     : {dispersion:.3f}")
    print(f"{Fore.GREEN}Entropy        : {entropy:.3f}")
    print(Fore.WHITE + "-" * 55)
    print(f"{Fore.MAGENTA}Pattern Type   : {category}")
    print(f"{Fore.CYAN}Confidence     : {confidence}")
    print(f"{Fore.LIGHTWHITE_EX}Explanation    : {explanation}")
    print(Fore.WHITE + "-" * 55)

    # Optional: Show visual plot
    if show_visual:
        plt.figure(figsize=(6, 4))
        plt.imshow(heatmap_norm, cmap='jet')
        plt.title(f"{category}\n{explanation}", fontsize=10)
        plt.axis('off')
        plt.colorbar(label="Focus Intensity")
        plt.tight_layout()
        plt.show()

    # Return structured data for later automation
    return {
        "image": image_path,
        "focus_ratio": round(focus_ratio, 3),
        "avg_intensity": round(avg_intensity, 3),
        "dispersion": round(dispersion, 3),
        "entropy": round(entropy, 3),
        "category": category,
        "confidence": confidence,
        "explanation": explanation
    }


# Example usage
if __name__ == "__main__":
    test_image = r"C:\Users\CHAITRIKA\Autism-predicting-system\gradcam\TS001_11_cam.png"
    explain_gradcam(test_image)
