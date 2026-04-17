import time, math   #used later to determine how long optimization takes, and math is used to help create target distributions
import numpy as np   #sampling, arrays etc. 
import matplotlib.pyplot as plt #creating plots
from scipy.optimize import minimize   #for training the quantum circuits
from qiskit import QuantumCircuit   #for building the quantum circuits
from qiskit.quantum_info import Statevector #for finding probabilities using born rule given quantum state

# --- Exact Math Utilities ---
def make_two_to_the_n_bitstrings(n): #generates all binary bitstrings with binary values from 0 to 2^n
    bitstrings = [format(i, f'0{n}b') for i in range(2**n)]
    return bitstrings

def get_target(name_targ_dstr):
    list_of_length_five_bitstrings = make_two_to_the_n_bitstrings(5) #list of all 32 bitstrings

    bit_string_prob = [] #will store the probability of each bitstring


    if name_targ_dstr == "biased_product":
        prob_each_bit_equal_one = [0.15, 0.70, 0.35, 0.80, 0.25]
        for b in list_of_length_five_bitstrings:
            bit_string_prob.append(np.prod([prob_each_bit_equal_one[i] if c == '1' else 1-prob_each_bit_equal_one[i] for i, c in enumerate(b)]))#multiply the probabilities of individual bits
            #together in order to get the probability of the entire bitstring.

    else:
        if name_targ_dstr == "clustered_parity":
            for bit_string in list_of_length_five_bitstrings:

                numberof_ones = bit_string.count('1')
                parity = bit_string.count('1') % 2

                p = 0.01 + (0.22 if bit_string in {"00000", "11111"} else 0) + (0.03 if parity else 0) ##adds some extra probability to a few bitstringsto cause entanglement

                p = p + (0.015 if numberof_ones in {1, 4} else 0)
                p = p + (0.04 if bit_string in {"00111", "11000", "01110", "10001"} else 0) #these two lines also add some probability for certain bitstring categories fo entanglement

                bit_string_prob.append(p)

        else: #this creates the long range distribution

            for b in list_of_length_five_bitstrings:
                x = [int(c) for c in b] #used to adjust the probabilities based on the numerical value of the bitstring
                p = 0.005 + (0.05 if x[0]==x[4] else 0) + (0.04 if x[1]==x[3] else 0) # creates long distance entanglement (between bit 0 and 4, and between bit 1 and 3)
                p = p+ (0.18 if b in {"00000", "11111"} else 0) + 0.015 * math.exp(-0.8 * min(sum(x), 5-sum(x))) #adds more entanglement

                sig = int(x[0]==x[4]) + int(x[1]==x[3])

                p += 0.02 if ((sig >= 1 and x[2]==1) or (sig == 0 and x[2]==0)) else 0
                bit_string_prob.append(p)

    normalized_prob_array = np.array(bit_string_prob) / sum(bit_string_prob) #take each probability over the sum total probability to ensure to normalize it
    return normalized_prob_array #;





def build_qcbm(n, params, depth, ent, rot): #makes the actual quantum circuit
    qc, it = QuantumCircuit(n), iter(params) #qc is the quantum circuit. it is the iterator over the parameter list


    def add_rot():
    
        for i in range(n):
            qc.ry(next(it), i) #always apply a y-axis rotation to each qubit
            if rot == "ry_rz": qc.rz(next(it), i) #only apply a z-axis rotation if the rotation scheme is ry_rz

    add_rot()#before entangling, we add one full rotation

    for _ in range(depth):
        for i, j in ([(q, q+1) for q in range(n-1)] if ent=="line" else [(i, j) for i in range(n) for j in range(i+1, n)]):
    #if ent = line, apply CNOTs just between adjacent bits, otherwise (if FULL) apply CNOTs between all bits
            qc.cx(i, j)
        add_rot() #add one more rotation after entangling
    return qc

def get_probs(n, params, d, e, r):
    p = np.clip(Statevector.from_instruction(build_qcbm(n, params, d, e, r)).probabilities(), 0, 1)
    #builds the circuit, finds the quantum state, finds the probability of all basis states, clips them, and normalizes them
    return p / p.sum()

def mmd2(X, Y, sigma=1.5): #computes the maximum mean disrepancy between the two sets with a gaussian kernel of width sigma
    def kernel(A, B):
        sq = np.sum(A**2, 1, keepdims=True) + np.sum(B**2, 1, keepdims=True).T - 2 * A @ B.T #square of the normal of A-B
        return np.exp(-np.maximum(sq, 0) / (2 * sigma))#exponentiate the negative of the value abve
    n, m = len(X), len(Y)
    kxx, kyy, kxy = kernel(X, X), kernel(Y, Y), kernel(X, Y)
    return (kxx.sum() - np.trace(kxx))/(n*(n-1)) + (kyy.sum() - np.trace(kyy))/(m*(m-1)) - 2*kxy.mean() #unbiased sample MMD^2 formula

#Actual Experiment
def run_experiment(target_name, t_idx, maxiter=300):
    n, bits = 5, make_two_to_the_n_bitstrings(5)
    target_p = get_target(target_name)
    archs = [(e, r, d) for e in ["full", "line"] for r in ["ry", "ry_rz"] for d in [1, 2, 3]] #creates all 12 architectures described in the paper
    results = []
    
    print(f"\n=== Target: {target_name} ===")
    for i, (ent, rot, depth) in enumerate(archs):
        rng = np.random.default_rng(2000 + 100 * t_idx + i) #random number generator depending on distribution
        n_params = (depth + 1) * (n * (2 if rot == "ry_rz" else 1)) #how many parameters the circuit has(corresponds to depth/entanglement)
        # Training samples (256)
        target_s_train = np.array([list(map(int, bits[j])) for j in rng.choice(32, 256, p=target_p)]) #draws 256 samples from the target distribution
        
        def obj(theta): #this is the function that the optimizer tries to minimize
            p = get_probs(n, theta, depth, ent, rot)
            model_s = np.array([list(map(int, bits[j])) for j in rng.choice(32, 256, p=p)])
            return mmd2(model_s, target_s_train) #returns difference between sample based target distribution and the quantum circuit distribution

        t0 = time.perf_counter()
        res = minimize(obj, 0.2*rng.standard_normal(n_params), method="COBYLA", options={"maxiter": maxiter, "rhobeg": 0.4})
        dur = time.perf_counter() - t0 #runs the minimizer on the function defined above and counts the time it takes
        
        # Final Evaluation using 512 new samples
        final_p = get_probs(n, res.x, depth, ent, rot)
        target_s_val = np.array([list(map(int, bits[j])) for j in rng.choice(32, 512, p=target_p)])
        model_s_val = np.array([list(map(int, bits[j])) for j in rng.choice(32, 512, p=final_p)])
        final_mmd = mmd2(model_s_val, target_s_val) #finds the MMD^2 between the optimized quantum circuit samples and the target distribution samples
        #in order to rank the final performance of all of the models 
        kl = np.sum(target_p[target_p>0] * np.log(target_p[target_p>0] / np.clip(final_p[target_p>0], 1e-12, 1)))
        
        label = f"{ent.upper()}-{rot.upper()}-d{depth}" #labels each quantum architecture
        results.append({'arch': label, 'mmd': final_mmd, 'kl': kl, 'p': final_p, 'time': dur, 'success': res.success})
        print(f" {label} | MMD: {final_mmd:.6f} | KL: {kl:.4f} | {dur:.1f}s") #prints the performance of each architecture. 
        
    return results, target_p, bits

def main():
    for i, target in enumerate(["biased_product", "clustered_parity", "long_range"]):
        results, target_p, bits = run_experiment(target, i)
        
        # Plot Architecture Comparison with Time Labels
        plt.figure(figsize=(12, 5))
        bars = plt.bar([r['arch'] for r in results], [r['mmd'] for r in results])
        plt.title(f"Optimized MMD$^2$ across 12 architectures ({target})")
        plt.ylabel("Final optimized sample MMD$^2$")
        plt.xticks(rotation=30, ha='right') #makes the plots of the performance comparison across 12 architectures
        
        ymax = max(r['mmd'] for r in results)
        for bar, r in zip(bars, results):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02*ymax, 
                     f"{r['time']:.1f}s", ha='center', fontsize=8)
        plt.tight_layout(); plt.show()
        
        # Best Distribution Comparison
        best = min(results, key=lambda x: x['mmd'])
        idx = np.argsort(target_p)[::-1][:16]
        plt.figure(figsize=(12, 4))
        plt.bar(np.arange(16)-0.2, target_p[idx], 0.4, label="Target")
        plt.bar(np.arange(16)+0.2, best['p'][idx], 0.4, label="Best QCBM")
        plt.xticks(np.arange(16), [bits[j] for j in idx], rotation=35, ha='right')
        plt.title(f"Best fit vs target ({target}) | {best['arch']}"); plt.legend(); plt.show() #plots best architecture distribution vs. the 
        #target distribution for all 3 of the target distributions.

if __name__ == "__main__":
    main()