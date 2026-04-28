import numpy as np

# Define bandit arms
def get_reward(arm, step=None):
    # Task 1.4: change arm 2 after step 2000
    if arm == 0:
        return np.random.uniform(-3, 2)
    elif arm == 1:
        if step is not None and step >= 2000:           # non-stationary change
            return np.random.uniform(-4, 3)             # changed distribution
        return np.random.uniform(4, 7)
    elif arm == 2:
        return np.random.uniform(1, 4)
    elif arm == 3:
        return np.random.uniform(-1, 9)
    elif arm == 4:
        return np.random.uniform(2, 5)


# TASK 1.1 Expected Reward
def expected_reward():

    means = [
        (-3 + 2) / 2,       
        (4 + 7) / 2,
        (1 + 4) / 2,
        (-1 + 9) / 2,
        (2 + 5) / 2
    ]                               # mean of uniform distribution is (a + b) / 2
    return sum(means) / 5


# TASK 1.2 Simulation (10 steps)
def simulate_random_actions():
    rewards = []
    for _ in range(10):
        arm = np.random.randint(0, 5)   # random arm selection
        r = get_reward(arm)             # get reward for selected arm
        rewards.append(r)               
    return np.mean(rewards)             # average reward over 10 steps


# TASK 1.3 epsilon-greedy
""" This function implements the epsilon-greedy algorithm for the multi-armed bandit problem. 
    It initializes estimated values (Q) for each arm, counts of how many times each arm has been selected, and a list to store rewards. For each step, it decides whether to explore (select a random arm with probability epsilon) or exploit (select the arm with the highest estimated value). After selecting an arm, it receives a reward, updates the counts and estimated values using the sample average method, and prints statistics every 100 steps.
    It also initializes the estimated values for each arm """

def epsilon_greedy(epsilon=0.1, steps=5000):    
    Q = np.zeros(5)                             # estimated values of each arm
    counts = np.zeros(5)                        # count of how many times each arm has been selected
    rewards = []
    results = []

    for step in range(1, steps + 1):            # loop through each step: 5000 times     
        if np.random.rand() < epsilon:          # with probability epsilon, select a random arm (exploration)
            arm = np.random.randint(0, 5)
        else:
            arm = np.argmax(Q)                  # with probability 1-epsilon, select the arm with the highest estimated value (exploitation)

        r = get_reward(arm)
        rewards.append(r)

        counts[arm] += 1

        # Sample average update
        Q[arm] += (r - Q[arm]) / counts[arm]
        
        if step % 100 == 0:
            total = np.sum(counts)
            percentages = (counts / total) * 100
            results.append((step, percentages.copy(), np.mean(rewards)))
        
    return results


# TASK 1.4 Non-stationary
# Here we are comparing: 
#   - Sample average
#   - Constant alpha
def non_stationary(steps=5000, alpha=0.02):
    print("\n--- Sample Average Method ---")
    Q = np.zeros(5)         
    counts = np.zeros(5)
    rewards = []
    results_sample = []

    # In this for loop, we are simulating the non-stationary environment by changing the reward distribution of arm 2 after step 2000.
    for step in range(1, steps + 1):
        # ε-greedy with ε = 0.1
        if np.random.rand() < 0.1:
            arm = np.random.randint(0, 5)
        else:
            arm = np.argmax(Q)

        r = get_reward(arm, step)  
        rewards.append(r)

        counts[arm] += 1
        Q[arm] += (r - Q[arm]) / counts[arm]        # sample average update

        if step % 100 == 0:
            total = np.sum(counts)
            percentages = (counts / total) * 100
            results_sample.append((step, percentages.copy(), np.mean(rewards)))

    print("\n--- Constant Alpha Method ---")
    Q = np.zeros(5)
    counts = np.zeros(5)
    rewards = []
    results_alpha = []
    for step in range(1, steps + 1):            # loop through each step: 5000 times
        if np.random.rand() < 0.1:
            arm = np.random.randint(0, 5)
        else:
            arm = np.argmax(Q)

        r = get_reward(arm, step)
        rewards.append(r)

        counts[arm] += 1
        Q[arm] += alpha * (r - Q[arm])

        if step % 100 == 0:
            total = np.sum(counts)
            percentages = (counts / total) * 100
            results_alpha.append((step, percentages.copy(), np.mean(rewards)))

    return results_sample, results_alpha


# TASK 1.5 Optimistic Initialization

def optimistic_initialization(steps=5000, alpha=0.02):
    Q = np.ones(5) * 6  # optimistic
    counts = np.zeros(5)
    rewards = []
    results = []

    for step in range(1, steps + 1):        # Alpha update method
        # greedy only
        arm = np.argmax(Q)

        r = get_reward(arm, step)
        rewards.append(r)

        counts[arm] += 1
        Q[arm] += alpha * (r - Q[arm])      # update with constant alpha

        if step % 100 == 0:
            total = np.sum(counts)
            percentages = (counts / total) * 100
            results.append((step, percentages.copy(), np.mean(rewards)))

    return results

def print_results(results, title):      # helper function to print results in a formatted way
    print(f"\n{title}")
    for step, perc, avg in results:
        print(f"\nStep {step}")
        for i in range(5):
            print(f"Arm {i+1}: {perc[i]:.2f}%")
        print(f"Average Reward: {avg:.3f}")


# MAIN
if __name__ == "__main__":


    print("TASK 1.1 Expected Reward:")
    print(expected_reward())

    # As I was having issues with the terminal (it was printing all the results at once), I added input statements to pause the      execution after each task)
    input("\nPress Enter to continue to TASK 1.2 Simulation...") 
    print("\nTASK 1.2 Simulation:")
    print(simulate_random_actions())
    input("\nPress Enter to continue to Task 1.3...")

    print("\nTASK 1.3 ε-Greedy:")
    results = epsilon_greedy()
    print_results(results, "TASK 1.3 ε-Greedy")    
    input("\nPress Enter to continue to Task 1.4...")  

    print("\nTASK 1.4 Non-Stationary:")
    res_sample, res_alpha = non_stationary()
    print_results(res_sample, "Sample Average Method")
    print_results(res_alpha, "Constant Alpha Method")
    input("\nPress Enter to continue to Task 1.5...")

    print("\nTASK 1.5 Optimistic Initialization:")
    results = optimistic_initialization()
    print_results(results, "TASK 1.5 Optimistic Initialization")