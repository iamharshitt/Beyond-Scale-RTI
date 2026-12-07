import argparse
import csv
import math
import sys

class BlackSwanEnvironment:
    def __init__(self, grid_size=10):
        self.grid_size = grid_size
        self.inverted = False
        
    def step(self, state, action):
        """
        Action Mapping: 0=UP, 1=RIGHT, 2=DOWN, 3=LEFT
        """
        x, y = state
        if self.inverted:
            if action == 0: y = max(0, y - 1)      # UP behaves as DOWN
            elif action == 1: x = max(0, x - 1)    # RIGHT behaves as LEFT
            elif action == 2: y = min(self.grid_size - 1, y + 1)
            elif action == 3: x = min(self.grid_size - 1, x + 1)
        else:
            if action == 0: y = min(self.grid_size - 1, y + 1)
            elif action == 1: x = min(self.grid_size - 1, x + 1)
            elif action == 2: y = max(0, y - 1)
            elif action == 3: x = max(0, x - 1)
            
        return (x, y)

class RTIContradictionDetector:
    def __init__(self, alpha=0.1, beta=2.5):
        self.alpha = alpha
        self.beta = beta
        self.reset()

    def reset(self):
        self.mu_s = None
        self.sigma_s2 = None

    def evaluate(self, predicted_prob):
        if not math.isfinite(predicted_prob) or not 0 <= predicted_prob <= 1:
            raise ValueError("Expected a finite probability between zero and one.")
        eps = 1e-15
        p = max(eps, min(1.0 - eps, predicted_prob))
        s_t = -math.log(p)
        
        if self.mu_s is None:
            self.mu_s = s_t
            self.sigma_s2 = 1e-5
            return False, s_t

        sigma_s = math.sqrt(self.sigma_s2)
        is_contradiction = s_t > (self.mu_s + self.beta * sigma_s)
        
        if not is_contradiction:
            self.mu_s = (1 - self.alpha) * self.mu_s + self.alpha * s_t
            self.sigma_s2 = (1 - self.alpha) * self.sigma_s2 + self.alpha * ((s_t - self.mu_s) ** 2)
            
        return is_contradiction, s_t

def run_gridworld_experiment():
    """Compare fixed and adaptive transition rules on identical observations."""
    environment = BlackSwanEnvironment()
    fixed = BlackSwanEnvironment()
    adaptive = BlackSwanEnvironment()
    detector = RTIContradictionDetector()
    center = (environment.grid_size // 2, environment.grid_size // 2)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("trial", "phase", "action", "fixed_correct", "adaptive_correct", "override_applied"))
    for trial, action in enumerate((*range(4), *range(4), *range(4)), start=1):
        environment.inverted = trial > 4
        actual = environment.step(center, action)
        fixed_correct = fixed.step(center, action) == actual
        adaptive_correct = adaptive.step(center, action) == actual
        flagged, _ = detector.evaluate(0.99 if adaptive_correct else 0.01)
        alternate_action = (action + 2) % 4
        override = flagged and adaptive.step(center, alternate_action) == actual
        if override:
            adaptive.inverted = not adaptive.inverted
            detector.reset()
        writer.writerow((
            trial, "inverted" if environment.inverted else "normal", action,
            int(fixed_correct), int(adaptive_correct), int(override),
        ))


# --- Plot Generation Function ---
def generate_thesis_plots():
    import matplotlib.pyplot as plt

    # Fixed example values illustrate a hypothesized recovery pattern.
    steps = [0, 1, 2, 3, 4, 5]
    standard_model_ll = [-5.0067, -4.9084, -4.8103, -4.7111, -4.6124, -4.5140]
    rti_model_ll = [-5.0067, -0.6931, -0.6931, -0.6931, -0.6931, -0.6931]

    plt.figure(figsize=(8.5, 5))
    
    # Custom styling parameters matching modern journal criteria
    plt.plot(steps, rti_model_ll, marker='o', linewidth=2.5, color='#2b6cb0', 
             label='RTI (structural override)')
    plt.plot(steps, standard_model_ll, marker='s', linewidth=2.5, linestyle='--', color='#e53e3e', 
             label='Gradient descent (example baseline)')

    # Visual marker for the exact boundary index where the rule changes
    plt.axvline(x=0, color='#718096', linestyle=':', alpha=0.8)
    plt.text(0.1, -2.8, 'Black Swan Distribution Shift Triggered (t = 0)', 
             color='#4a5568', fontsize=9.5, fontstyle='italic')

    # Formatting and labels
    plt.title('Illustrative Recovery Curves (Hardcoded Values)', fontsize=13, fontweight='bold', pad=12)
    plt.xlabel('Time Steps Post-Contradiction Event ($t$)', fontsize=11)
    plt.ylabel('Model Log-Likelihood $\\log P(D_{new} \\mid M_t)$', fontsize=11)
    plt.grid(True, linestyle=':', alpha=0.5)
    plt.xticks(steps)
    plt.ylim(-5.5, 0.0)
    plt.legend(loc='lower right', frameon=True, facecolor='#f7fafc', edgecolor='#e2e8f0')
    
    plt.tight_layout()
    plt.savefig('RTI_vs_Gradient_Recovery_Velocity.png', dpi=300)
    print("Plot image saved successfully as 'RTI_vs_Gradient_Recovery_Velocity.png'")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the toy gridworld experiment or render the illustrative figure.")
    parser.add_argument("--experiment", action="store_true", help="Print gridworld observations as CSV.")
    if parser.parse_args().experiment:
        run_gridworld_experiment()
    else:
        generate_thesis_plots()
