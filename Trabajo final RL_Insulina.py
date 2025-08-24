# Trabajo Final: Aprendizaje por Refuerzo
# Autor: Belen, Santiago Francisco
# Docentes: Miguel Augusto Azar

# --- LIBRERÍAS ---
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import random
import matplotlib.pyplot as plt
import seaborn as sns
import time
from scipy.stats import skewnorm
from itertools import product

# --- ENTORNO ---
class PatientEnv(gym.Env):
    metadata = {'render_modes': ['human']}
    def __init__(self):
        super(PatientEnv, self).__init__()
        self.observation_space = spaces.Discrete(6)
        self.action_space = spaces.Discrete(7)
        # Parámetros de simulación
        self.ENABLE_MEALS = True
        self.ENABLE_INFECTIONS = True
        self.ENABLE_METABOLIC_NOISE = True
        self.ENABLE_RANDOM_STARTING_GLUCOSE = True
        self.PROB_MEAL = 0.15
        self.MEAL_STRENGTH_MG_DL = (50, 100)
        self.PROB_INFECTION = 0.05
        self.INFECTION_SENSITIVITY_REDUCTION = 0.6
        self.INFECTION_STRESS_GLUCOSE = 10
        self.METABOLIC_NOISE_MG_DL = (-5, 5)
        # Atributos de estado y configuración
        self.state_labels = ["Hipo. Sev.", "Hipo. Leve", "Normal Bajo", "Normal Alto", "Hiper. Leve", "Hiper. Alto"]
        self.action_labels = ["-2 UI", "-1 UI", "Mantener", "+1 UI", "+2 UI", "+3 UI", "+4 UI"]
        self.reward_table = {0: -50, 1: -25, 2: 10, 3: 10, 4: -5, 5: -10}
        self.max_steps = 30
        self.reset()

    def _map_glucose_to_state(self, glucose):
        if glucose < 50: return 0
        elif 50 <= glucose <= 69: return 1
        elif 70 <= glucose <= 90: return 2
        elif 91 <= glucose <= 125: return 3
        elif 126 <= glucose <= 180: return 4
        else: return 5

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if self.ENABLE_RANDOM_STARTING_GLUCOSE:
            self.glucose_mg_dl = np.clip(skewnorm.rvs(a=4, loc=160, scale=40, random_state=self.np_random), 40, 300)
        else:
            self.glucose_mg_dl = 180.0
        
        profiles = {"resistente": (25, 35), "intermedio": (35, 45), "sensible": (45, 55)}
        chosen_profile = self.np_random.choice(list(profiles.keys()), p=[0.7, 0.2, 0.1])
        self.patient_sensitivity = self.np_random.uniform(*profiles[chosen_profile])
        
        self.current_step = 0
        self.hypo_counter = 0
        self.is_infected = False
        self.infection_duration = 0
        return self._map_glucose_to_state(self.glucose_mg_dl), {}

    def step(self, action):
        initial_state = self._map_glucose_to_state(self.glucose_mg_dl)
        effective_sensitivity = self.patient_sensitivity
        
        if self.is_infected:
            effective_sensitivity *= self.INFECTION_SENSITIVITY_REDUCTION
            self.glucose_mg_dl += self.INFECTION_STRESS_GLUCOSE
            self.infection_duration -= 1
            if self.infection_duration <= 0: self.is_infected = False
        elif self.ENABLE_INFECTIONS and self.np_random.random() < self.PROB_INFECTION:
            self.is_infected = True
            self.infection_duration = self.np_random.integers(4, 9)

        dose_map = {0: -2, 1: -1, 2: 0, 3: 1, 4: 2, 5: 3, 6: 4}
        self.glucose_mg_dl -= dose_map[action] * effective_sensitivity

        meal_occurred = False
        if self.ENABLE_MEALS and self.np_random.random() < self.PROB_MEAL:
            self.glucose_mg_dl += self.np_random.uniform(*self.MEAL_STRENGTH_MG_DL)
            meal_occurred = True

        if self.ENABLE_METABOLIC_NOISE:
            self.glucose_mg_dl += self.np_random.uniform(*self.METABOLIC_NOISE_MG_DL)

        self.glucose_mg_dl = np.clip(self.glucose_mg_dl, 20, 300)
        next_state = self._map_glucose_to_state(self.glucose_mg_dl)
        reward = self.reward_table[next_state]

        if initial_state == 5 and action >= 5 and next_state < 5: reward += 5
        if initial_state == 5 and action in [3, 4] and next_state == 5: reward -= 3

        hypo_event = 1 if next_state <= 1 else 0
        self.hypo_counter = self.hypo_counter + 1 if hypo_event else 0
        if self.hypo_counter >= 3: reward -= 15

        self.current_step += 1
        terminated = self.current_step >= self.max_steps
        info = {'hypo_event': hypo_event, 'glucose_mg_dl': self.glucose_mg_dl, 
                'meal_occurred': meal_occurred, 'is_infected': self.is_infected}
        return next_state, reward, terminated, False, info

# --- Q-LEARNING ---
def train_q_learning_agent(env, p):
    q_table = np.zeros([env.observation_space.n, env.action_space.n])
    rewards_history, hypo_rate_history, epsilon_history = [], [], []
    epsilon = p['epsilon']
    
    for i in range(p['episodes']):
        state, _ = env.reset()
        total_reward, episode_hypo_events, steps = 0, 0, 0
        terminated = False
        while not terminated:
            epsilon_history.append(epsilon)
            action = env.action_space.sample() if random.uniform(0, 1) < epsilon else np.argmax(q_table[state])
            next_state, reward, terminated, _, info = env.step(action)
            
            old_value = q_table[state, action]
            next_max = np.max(q_table[next_state])
            new_value = old_value + p['alpha'] * (reward + p['gamma'] * next_max - old_value)
            q_table[state, action] = new_value
            
            state = next_state
            total_reward += reward
            episode_hypo_events += info['hypo_event']
            steps += 1

        rewards_history.append(total_reward)
        hypo_rate_history.append(episode_hypo_events / steps)
        epsilon = max(p['epsilon_min'], epsilon * p['epsilon_decay'])
    return q_table, rewards_history, hypo_rate_history, epsilon_history

# --- VISUALIZACIÓN Y ANÁLISIS ---
def plot_results(results, clinical_winner, top_agents_for_plotting):
    print("\n--- GENERANDO VISUALIZACIONES ---")
    env = PatientEnv()

    # Gráfico de Convergencia
    plt.figure(figsize=(14, 7))
    window = 1500
    for r in top_agents_for_plotting:
        moving_avg = np.convolve(r['rewards'], np.ones(window)/window, mode='valid')
        label = f"{r['persona_name']} (ep={r['episodes']//1000}k, α={r['alpha']}, ε-decay={r['epsilon_decay']})"
        plt.plot(moving_avg, label=label, linewidth=2)
    plt.title('Comparación de Convergencia de Agentes Notables')
    plt.xlabel(f'Episodios (Media móvil de {window})')
    plt.ylabel('Recompensa Promedio')
    plt.grid(True)
    plt.legend(fontsize='small')  
    plt.savefig("grafico_convergencia.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("Gráfico de convergencia guardado.")

    # Gráfico de Epsilon
    plt.figure(figsize=(14, 7))
    for r in top_agents_for_plotting:
        eps_per_episode = [r['epsilon_history'][i] for i in range(0, len(r['epsilon_history']), env.max_steps)]
        plt.plot(eps_per_episode, label=f"{r['persona_name']} (decay={r['epsilon_decay']})")
    plt.title('Curvas de Decaimiento de Epsilon')
    plt.xlabel('Episodios'); plt.ylabel('Valor de Epsilon')
    plt.grid(True); plt.legend(); plt.savefig("grafico_epsilon.png", dpi=150)
    plt.close()
    print("Gráfico de decaimiento de epsilon guardado.")

    # Heatmap del Mejor
    plt.figure(figsize=(12, 7))
    sns.heatmap(clinical_winner['q_table'], annot=True, fmt=".2f", cmap="viridis",
                xticklabels=env.action_labels, yticklabels=env.state_labels)
    plt.title(f"Heatmap de la Política del Agente Ganador: {clinical_winner['persona_name']}")
    plt.xlabel('Acción'); plt.ylabel('Estado del Paciente')
    plt.tight_layout(); plt.savefig(f"heatmap_ganador.png", dpi=150)
    plt.close()
    print(f"Heatmap del agente '{clinical_winner['persona_name']}' guardado.")

def display_summary(results):
    print("\n" + "="*50 + "\n--- RANKINGS CUANTITATIVOS DE RESULTADOS ---\n" + "="*50)
    
    # Ranking por Recompensa
    print("\n--- Top 5 Agentes por Recompensa (Eficacia) ---")
    sorted_by_reward = sorted(results, key=lambda x: x['performance'], reverse=True)
    print("{:<15} | {:<20} | {:<20}".format("Agente", "Recompensa Prom.", "Tasa de Hipos"))
    print("-" * 60)
    for r in sorted_by_reward[:5]:
        print(f"{r['persona_name']:<15} | {r['performance']:<20.2f} | {r['hypo_rate']:<20.2%}")

    # Ranking por Seguridad
    print("\n--- Top 5 Agentes por Seguridad (Baja Hipoglucemia) ---")
    sorted_by_safety = sorted(results, key=lambda x: x['hypo_rate'])
    print("{:<15} | {:<20} | {:<20}".format("Agente", "Tasa de Hipos", "Recompensa Prom."))
    print("-" * 60)
    for r in sorted_by_safety[:5]:
        print(f"{r['persona_name']:<15} | {r['hypo_rate']:<20.2%} | {r['performance']:<20.2f}")
    print("\n" + "="*50 + "\n")

# --- HYPER PARAMETROS ---
if __name__ == '__main__':
    SEED = 42
    random.seed(SEED)
    np.random.seed(SEED)
    
    param_grid = {
        "episodes": [50000, 100000],
        "alpha": [0.05, 0.1],
        "gamma": [0.99],
        "epsilon_decay": [0.9999, 0.99995],
        "epsilon_min": [0.01]
    }
    
    keys, values = param_grid.keys(), param_grid.values()
    hyperparameter_sets = [dict(zip(keys, v)) for v in product(*values)]
    for i, p in enumerate(hyperparameter_sets):
        p['epsilon'] = 1.0
        p['name'] = f"config_{i+1}"
        p['persona_name'] = f"Agente {i+1}"

    results = []
    total_start_time = time.time()
    print(f"===== PRUEBAS: {len(hyperparameter_sets)} experimentos =====")

    for params in hyperparameter_sets:
        print(f"\n--- Probando {params['persona_name']} ---")
        start_time = time.time()
        env = PatientEnv()
        env.reset(seed=SEED)
        env.action_space.seed(SEED)
        
        q_table, rewards, hypos, eps_history = train_q_learning_agent(env, params)
        
        metric_window = -int(params['episodes'] * 0.1)
        performance = np.mean(rewards[metric_window:])
        hypo_rate = np.mean(hypos[metric_window:])
        
        results.append({**params, 'q_table': q_table, 'rewards': rewards, 
                        'hypos': hypos, 'epsilon_history': eps_history,
                        'performance': performance, 'hypo_rate': hypo_rate,
                        'time': time.time() - start_time})
        print(f"Completado en {results[-1]['time']:.2f}s. Rendimiento: {performance:.2f}, Tasa Hipos: {hypo_rate:.2%}")

    if results:
        display_summary(results)
        
        sorted_by_reward = sorted(results, key=lambda x: x['performance'], reverse=True)
        sorted_by_safety = sorted(results, key=lambda x: x['hypo_rate'])
        clinical_winner = sorted_by_safety[0]
        
        # Graficar top 5
        top_agents_for_plotting = list({
            agent['name']: agent for agent in sorted_by_reward[:5] + sorted_by_safety[:5]
        }.values())

        plot_results(results, clinical_winner, top_agents_for_plotting)
        
        print(f"\nSeleccionando al ganador clínico '{clinical_winner['persona_name']}' para análisis detallado.")
        analysis_env = PatientEnv()

    print(f"\nCompleto en {time.time() - total_start_time:.2f} segundos.")