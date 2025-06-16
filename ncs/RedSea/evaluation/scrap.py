import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import scipy

# Generate light-tailed data (e.g., a truncated distribution)
data = np.clip(np.random.beta(1,3, 1000), 0, 1)  # Light-tailed compared to Uniform


# Theoretical quantiles (Uniform[0,1])
n = len(data)
theoretical_q = np.linspace(0, 1, n, endpoint=False) + 0.5 / n
theoretical_q = np.sort(theoretical_q)

# Empirical quantiles
empirical_q = np.sort(data)

"""
# Plot
plt.figure(figsize=(8, 6))
sns.scatterplot(x=theoretical_q, y=empirical_q, label='Empirical vs Uniform')
plt.plot([0, 1], [0, 1], 'k--', label='Uniform Reference')
plt.xlabel('Theoretical Quantiles (Uniform[0,1])')
plt.ylabel('Empirical Quantiles')
plt.title('Q-Q Plot: Light-Tailed Data vs Uniform[0,1]')
plt.legend()
plt.grid(True)
plt.show()"""
#plt.hist(data)
#plt.show()

stats.kstest(x, stats.norm.cdf)