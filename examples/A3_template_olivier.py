"""Assignment 3 template code."""

# Standard library
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import matplotlib.pyplot as plt
import mujoco as mj
import numpy as np
import numpy.typing as npt
from mujoco import viewer
from deap import base, creator, tools
from functools import partial
import copy

# Local libraries
from ariel import console
from ariel.body_phenotypes.robogen_lite.constructor import (
    construct_mjspec_from_graph,
)
from ariel.body_phenotypes.robogen_lite.decoders.hi_prob_decoding import (
    HighProbabilityDecoder,
    save_graph_as_json,
)
from ariel.ec.genotypes.nde import NeuralDevelopmentalEncoding
from ariel.simulation.controllers.controller import Controller
from ariel.simulation.environments import OlympicArena
from ariel.utils.renderers import single_frame_renderer, video_renderer
from ariel.utils.runners import simple_runner
from ariel.utils.tracker import Tracker
from ariel.utils.video_recorder import VideoRecorder



# Type Checking
if TYPE_CHECKING:
    from networkx import DiGraph

# Type Aliases
type ViewerTypes = Literal["launcher", "video", "simple", "no_control", "frame"]

# --- RANDOM GENERATOR SETUP --- #
SEED = 42
RNG = np.random.default_rng(SEED)
np.random.seed(SEED)

# --- DATA SETUP ---
SCRIPT_NAME = __file__.split("/")[-1][:-3]
CWD = Path.cwd()
DATA = CWD / "__data__" / SCRIPT_NAME
DATA.mkdir(exist_ok=True)

# Global variables
SPAWN_POS = [-0.8, 0, 2]
NUM_OF_MODULES = 30
TARGET_POSITION = [5, 0, 0.5]

INPUT_MAX = 0
OUTPUT_MAX = 0
BODY_GENOTYPE_SIZE = 64 * 3
CTRL_GENO_SIZE = 425 # added some bias and safety 
GENOTYPE_SIZE = BODY_GENOTYPE_SIZE + CTRL_GENO_SIZE



def fitness_function(history: list[float]) -> float:
    xt, yt, zt = TARGET_POSITION
    xc, yc, zc = history[-1]
    #x0, y0, z0 = history[0]

    # Minimize the distance --> maximize the negative distance
    cartesian_distance = np.sqrt(
        (xt - xc) ** 2 + (yt - yc) ** 2 + (zt - zc) ** 2,
    )
    return  - cartesian_distance 

# def fitness_function(history: list[float]) -> float:
#     xt, yt, zt = TARGET_POSITION
#     pos = np.array(history)  # shape (T,3)
#     start = pos[0]
#     end = pos[-1]

#     # total displacement (sustained movement)
#     displacements = np.linalg.norm(pos - start, axis=1)  # progressive distances
#     max_disp = np.max(displacements)
#     mean_disp = np.mean(displacements)

#     # distance to target at end
#     dist_to_target = np.linalg.norm(np.array([xt, yt, zt]) - end)

#     # reward early motion: average of first N steps displacement
#     N = min(5, len(displacements))
#     early_motion = np.mean(displacements[:N])

#     # Combine: reward sustained motion and early motion, penalize distance
#     fitness = 1.5 * max_disp + 1.0 * mean_disp + 2.0 * early_motion - 0.7 * dist_to_target

#     # threshold to remove statues
#     if max_disp < 0.05:
#         return -1e5

#     return float(fitness)


def show_xpos_history(history: list[float]) -> None:
    # Create a tracking camera
    camera = mj.MjvCamera()
    camera.type = mj.mjtCamera.mjCAMERA_FREE
    camera.lookat = [2.5, 0, 0]
    camera.distance = 10
    camera.azimuth = 0
    camera.elevation = -90

    # Initialize world to get the background
    mj.set_mjcb_control(None)
    world = OlympicArena()
    model = world.spec.compile()
    data = mj.MjData(model)
    save_path = str(DATA / "background.png")
    single_frame_renderer(
        model,
        data,
        camera=camera,
        save_path=save_path,
        save=True,
    )

    # Setup background image
    img = plt.imread(save_path)
    _, ax = plt.subplots()
    ax.imshow(img)
    w, h, _ = img.shape

    # Convert list of [x,y,z] positions to numpy array
    pos_data = np.array(history)

    # Calculate initial position
    x0, y0 = int(h * 0.483), int(w * 0.815)
    xc, yc = int(h * 0.483), int(w * 0.9205)
    ym0, ymc = 0, SPAWN_POS[0]

    # Convert position data to pixel coordinates
    pixel_to_dist = -((ymc - ym0) / (yc - y0))
    pos_data_pixel = [[xc, yc]]
    for i in range(len(pos_data) - 1):
        xi, yi, _ = pos_data[i]
        xj, yj, _ = pos_data[i + 1]
        xd, yd = (xj - xi) / pixel_to_dist, (yj - yi) / pixel_to_dist
        xn, yn = pos_data_pixel[i]
        pos_data_pixel.append([xn + int(xd), yn + int(yd)])
    pos_data_pixel = np.array(pos_data_pixel)

    # Plot x,y trajectory
    ax.plot(x0, y0, "kx", label="[0, 0, 0]")
    ax.plot(xc, yc, "go", label="Start")
    ax.plot(pos_data_pixel[:, 0], pos_data_pixel[:, 1], "b-", label="Path")
    ax.plot(pos_data_pixel[-1, 0], pos_data_pixel[-1, 1], "ro", label="End")

    # Add labels and title
    ax.set_xlabel("X Position")
    ax.set_ylabel("Y Position")
    ax.legend()

    # Title
    plt.title("Robot Path in XY Plane")

    # Show results
    plt.show()


def make_nn_controller(weights):
    def nn_controller(model: mj.MjModel, data: mj.MjData) -> npt.NDArray[np.float64]:
        global INPUT_MAX, OUTPUT_MAX

        input_size = len(data.qpos)
        hidden_size = 8
        output_size = model.nu

        if input_size > INPUT_MAX:
            INPUT_MAX = input_size
            print("new max input:", INPUT_MAX)
        if output_size > OUTPUT_MAX:
            OUTPUT_MAX = output_size
            print("new max output:", OUTPUT_MAX)

        # required sizes
        w1_size = input_size * hidden_size
        w2_size = hidden_size * hidden_size
        w3_size = hidden_size * output_size
        total_needed = w1_size + w2_size + w3_size

        # make sure we have exactly total_needed elements:
        # - if weights shorter, np.resize repeats elements until it's long enough
        # - if weights longer, np.resize truncates the extra elements
        w_flat = np.resize(weights, total_needed).astype(np.float64)

        # Optional: small scaling to ensure weights aren't tiny (tweakable)
        # w_flat = w_flat * 1.0

        # slice into matrices
        offset = 0
        w1 = w_flat[offset : offset + w1_size].reshape(input_size, hidden_size)
        offset += w1_size
        w2 = w_flat[offset : offset + w2_size].reshape(hidden_size, hidden_size)
        offset += w2_size
        w3 = w_flat[offset : offset + w3_size].reshape(hidden_size, output_size)

        # controller forward
        inputs = data.qpos
        layer1 = np.tanh(np.dot(inputs, w1))
        layer2 = np.tanh(np.dot(layer1, w2))
        outputs = np.tanh(np.dot(layer2, w3))

        #scale the outputs
        return outputs * np.pi

    return nn_controller


def experiment(
    robot: Any,
    controller: Controller,
    duration: int = 15,
    mode: ViewerTypes = "viewer",
) -> None:
    """Run the simulation with random movements."""
    # ==================================================================== #
    # Initialise controller to controller to None, always in the beginning.
    mj.set_mjcb_control(None)  # DO NOT REMOVE

    # Initialise world
    # Import environments from ariel.simulation.environments
    world = OlympicArena()

    # Spawn robot in the world
    # Check docstring for spawn conditions
    world.spawn(robot.spec, spawn_position=SPAWN_POS)

    # Generate the model and data
    # These are standard parts of the simulation USE THEM AS IS, DO NOT CHANGE
    model = world.spec.compile()
    data = mj.MjData(model)

    # Reset state and time of simulation
    mj.mj_resetData(model, data)

    # Pass the model and data to the tracker
    if controller.tracker is not None:
        controller.tracker.setup(world.spec, data)

    # Set the control callback function
    # This is called every time step to get the next action.
    args: list[Any] = []  # IF YOU NEED MORE ARGUMENTS ADD THEM HERE!
    kwargs: dict[Any, Any] = {}  # IF YOU NEED MORE ARGUMENTS ADD THEM HERE!

    mj.set_mjcb_control(
        lambda m, d: controller.set_control(m, d, *args, **kwargs),
    )

    # ------------------------------------------------------------------ #
    match mode:
        case "simple":
            # This disables visualisation (fastest option)
            simple_runner(
                model,
                data,
                duration=duration,
            )
        case "frame":
            # Render a single frame (for debugging)
            save_path = str(DATA / "robot.png")
            single_frame_renderer(model, data, save=True, save_path=save_path)
        case "video":
            # This records a video of the simulation
            path_to_video_folder = str(DATA / "videos")
            video_recorder = VideoRecorder(output_folder=path_to_video_folder)

            # Render with video recorder
            video_renderer(
                model,
                data,
                duration=duration,
                video_recorder=video_recorder,
            )
        case "launcher":
            # This opens a liver viewer of the simulation
            viewer.launch(
                model=model,
                data=data,
            )
        case "no_control":
            # If mj.set_mjcb_control(None), you can control the limbs manually.
            mj.set_mjcb_control(None)
            viewer.launch(
                model=model,
                data=data,
            )
    # ==================================================================== #

def evaluate_fn(individual):
    # get body genes
    body_genes = np.array(individual[:192], dtype=np.float32)
    type_p_genes = body_genes[0:64]
    conn_p_genes = body_genes[64:128]
    rot_p_genes  = body_genes[128:192]

    # get controller genes
    ctrl_genes = np.array(individual[192:], dtype=np.float32)
    genotype = [
        type_p_genes,
        conn_p_genes,
        rot_p_genes,
    ]

    nde = NeuralDevelopmentalEncoding(number_of_modules=NUM_OF_MODULES)
    p_matrices = nde.forward(genotype)

    # Decode the high-probability graph
    hpd = HighProbabilityDecoder(NUM_OF_MODULES)
    robot_graph: DiGraph[Any] = hpd.probability_matrices_to_graph(
        p_matrices[0],
        p_matrices[1],
        p_matrices[2],
    )

    core = construct_mjspec_from_graph(robot_graph)

    tracker = Tracker(
        mujoco_obj_to_find=mj.mjtObj.mjOBJ_GEOM,
        name_to_bind="core",
    )

    ctrl = Controller(
        controller_callback_function=make_nn_controller(ctrl_genes),
        tracker=tracker,
    )

    try:
        # Run simulation
        experiment(robot=core, controller=ctrl, mode="simple")

        hist = tracker.history.get("xpos", None)
        if hist is None or len(hist) == 0:
            return (-1e6,)

        traj = np.array(hist[0])
        if traj.ndim != 2 or traj.shape[1] < 3 or not np.isfinite(traj).all():
            return (-1e6,)

        # Motion gate: punish robots that barely move
        start = traj[0]
        end = traj[-1]
        displacement = np.linalg.norm(end - start)
        MIN_DISPLACEMENT = 0.05
        if displacement < MIN_DISPLACEMENT:
            return (-1e6,)

        # **Use your existing fitness function**
        fitness = fitness_function(traj)

        # Safety clamp
        if not np.isfinite(fitness) or abs(fitness) > 1e3:
            return (-1e6,)

        return (float(fitness),)

    except Exception as e:
        print("Simulation failed during evaluation:", e)
        return (-1e6,)

    # experiment(robot=core, controller=ctrl, mode="simple") # run the robot

    # xpos = tracker.history["xpos"][0]
    # x0, y0, z0 = xpos[0]
    # x1, y1, z1 = xpos[-1]
    # displacement = np.sqrt((x1 - x0) ** 2 + (y1 - y0) ** 2 + (z1 - z0) ** 2) # check for movement

    # if displacement < 0.05:
    #     # Punish completely still robots
    #     return (-1e5,)

    # fitness = fitness_function(tracker.history["xpos"][0])
    # print(fitness)
    # return (fitness,)

def sanitize_individual(ind):
    body_genes_len = 192  # your body genes
    # Clamp body genes between 0 and 1
    ind[:body_genes_len] = np.clip(ind[:body_genes_len], 0, 1)
    # Controller genes are left untouched (can be any float)
    return ind

# def reflect_bounds(ind, lower=-1, upper=1):
#     for i, x in enumerate(ind):
#         if x < lower:
#             ind[i] = lower + (lower - x)
#         elif x > upper:
#             ind[i] = upper - (x - upper)
#     return ind

def setup_deap():
    num_params = GENOTYPE_SIZE 

    # Define fitness (maximize distance)
    creator.create("FitnessMax", base.Fitness, weights=(1.0,))
    creator.create("Individual", list, fitness=creator.FitnessMax)

    toolbox = base.Toolbox()

    # Initialize body genes in [0,1] and controller genes in [-5,5]
    def init_individual():
        body_genes = [RNG.random() for _ in range(192)]
        ctrl_genes = [RNG.uniform(-10, 10) for _ in range(num_params - 192)]
        return creator.Individual(body_genes + ctrl_genes)
    
    #toolbox.register("individual", tools.initRepeat, creator.Individual, toolbox.attr_param, n=num_params)
    toolbox.register("individual", init_individual)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)

    # Operators
    toolbox.register("mate", tools.cxBlend, alpha = 0.5)
    toolbox.register("mutate", tools.mutPolynomialBounded, eta = 5, low=[0]*192 + [-5]*(num_params-192),
        up=[1]*192 + [5]*(num_params-192), indpb = 0.40)
    toolbox.register("select", tools.selTournament, tournsize=5)
    toolbox.register("evaluate", partial(evaluate_fn))

    return toolbox

# def run_evo(pop_size = 20, ngen = 10):
    toolbox = setup_deap()
    population = toolbox.population(n=pop_size)

    # Evaluate initial population
    for ind in population:
        ind.fitness.values = toolbox.evaluate(ind)

    for gen in range(ngen):
        print(f"Generation {gen}:")
        print(INPUT_MAX)
        print(OUTPUT_MAX)

        parents = toolbox.select(population, len(population))
        parents = list(map(toolbox.clone, parents))

        # Apply crossover + mutation to generate offspring
        offspring = []
        # Apply crossover + mutation
        for c1, c2 in zip(parents[::2], parents[1::2]):
            if RNG.random() < 0.7:  # crossover prob
                toolbox.mate(c1, c2)
                del c1.fitness.values, c2.fitness.values
            offspring.extend([c1, c2])
        for mut in offspring:
            if RNG.random() < 0.3:  # mutation prob
                toolbox.mutate(mut)
                sanitize_individual(mut)
                del mut.fitness.values

        # Re-evaluate invalid individuals
        invalid = [ind for ind in offspring if not ind.fitness.valid]
        for ind in invalid:
            ind.fitness.values = toolbox.evaluate(ind)

        # Combine parents and offspring
        combined = population + offspring  # 2N individuals

        # Tournament selection: pick N winners
        population[:] = toolbox.select(combined, len(population))


        # Report best
        best = tools.selBest(population, 1)[0]
        print("Best fitness:", best.fitness.values[0])


    return copy.deepcopy(tools.selBest(population, 1)[0])

def run_evo(pop_size=20, ngen=10, stagnation_limit=5, mutation_boost=0.5, injection_ratio=0.2):
    toolbox = setup_deap()
    population = toolbox.population(n=pop_size)

    # Evaluate initial population
    for ind in population:
        ind.fitness.values = toolbox.evaluate(ind)

    best_fitness_history = []
    stagnation_counter = 0

    for gen in range(ngen):
        print(f"Generation {gen}:")
        print(INPUT_MAX, OUTPUT_MAX)

        # Selection
        parents = toolbox.select(population, len(population))
        parents = list(map(toolbox.clone, parents))

        # Crossover
        offspring = []
        for c1, c2 in zip(parents[::2], parents[1::2]):
            if RNG.random() < 0.7:
                toolbox.mate(c1, c2)
                del c1.fitness.values, c2.fitness.values
            offspring.extend([c1, c2])

        # Adaptive mutation
        for mut in offspring:
            # base mutation probability
            mut_prob = 0.3
            # increase mutation during stagnation
            if stagnation_counter > 0:
                mut_prob += mutation_boost * (stagnation_counter / stagnation_limit)
            if RNG.random() < mut_prob:
                toolbox.mutate(mut)
                sanitize_individual(mut)
                del mut.fitness.values

        # Evaluate invalid individuals
        invalid = [ind for ind in offspring if not ind.fitness.valid]
        for ind in invalid:
            ind.fitness.values = toolbox.evaluate(ind)

        # Combine and select next generation
        combined = population + offspring
        population[:] = toolbox.select(combined, len(population))

        # Track best
        best = tools.selBest(population, 1)[0]
        best_fitness_history.append(best.fitness.values[0])
        print("Best fitness:", best.fitness.values[0])

        # Detect stagnation
        if len(best_fitness_history) > 1 and best.fitness.values[0] <= max(best_fitness_history[:-1]):
            stagnation_counter += 1
        else:
            stagnation_counter = 0

        # Inject new individuals if stagnating
        if stagnation_counter >= stagnation_limit:
            print(f"Stagnation detected at generation {gen}. Injecting {int(pop_size * injection_ratio)} new individuals.")
            for _ in range(int(pop_size * injection_ratio)):
                new_ind = toolbox.individual()
                new_ind.fitness.values = toolbox.evaluate(new_ind)
                population.append(new_ind)
            stagnation_counter = 0  # reset counter

        # Optional: selectively mutate worst individuals
        worst_inds = tools.selWorst(population, max(1, pop_size // 5))
        for w in worst_inds:
            toolbox.mutate(w)
            sanitize_individual(w)
            w.fitness.values = toolbox.evaluate(w)

    # Return a safe copy of the best individual
    return copy.deepcopy(tools.selBest(population, 1)[0])


def rebuild_robot_from_genotype(best):
    body_genes = np.array(best[:192], dtype=np.float32)
    ctrl_genes = np.array(best[192:], dtype=np.float32)

    genotype = [
        body_genes[0:64],
        body_genes[64:128],
        body_genes[128:192],
    ]

    nde = NeuralDevelopmentalEncoding(number_of_modules=NUM_OF_MODULES)
    p_matrices = nde.forward(genotype)

    hpd = HighProbabilityDecoder(NUM_OF_MODULES)
    robot_graph = hpd.probability_matrices_to_graph(
        p_matrices[0], p_matrices[1], p_matrices[2]
    )

    robot_spec = construct_mjspec_from_graph(robot_graph)
    return robot_spec, ctrl_genes


def main() -> None:
    """Entry point."""
    # ? ------------------------------------------------------------------ #
    # type_p_genes = RNG.random(genotype_size).astype(np.float32)
    # conn_p_genes = RNG.random(genotype_size).astype(np.float32)
    # rot_p_genes = RNG.random(genotype_size).astype(np.float32)

    # genotype = [
    #     type_p_genes,
    #     conn_p_genes,
    #     rot_p_genes,
    # ]

    # nde = NeuralDevelopmentalEncoding(number_of_modules=NUM_OF_MODULES)
    # p_matrices = nde.forward(genotype)

    # # Decode the high-probability graph
    # hpd = HighProbabilityDecoder(NUM_OF_MODULES)
    # robot_graph: DiGraph[Any] = hpd.probability_matrices_to_graph(
    #     p_matrices[0],
    #     p_matrices[1],
    #     p_matrices[2],
    # )

    # # ? ------------------------------------------------------------------ #
    # # Save the graph to a file
    # save_graph_as_json(
    #     robot_graph,
    #     DATA / "robot_graph.json",
    # )


    # # ? ------------------------------------------------------------------ #
    # # Print all nodes
    # core = construct_mjspec_from_graph(robot_graph)

    # # ? ------------------------------------------------------------------ #
    # mujoco_type_to_find = mj.mjtObj.mjOBJ_GEOM
    # name_to_bind = "core"
    # tracker = Tracker(
    #     mujoco_obj_to_find=mujoco_type_to_find,
    #     name_to_bind=name_to_bind,
    # )

    # # ? ------------------------------------------------------------------ #
    # # Simulate the robot
    # ctrl = Controller(
    #     controller_callback_function=nn_controller,
    #     # controller_callback_function=random_move,
    #     tracker=tracker,
    # )

    # Run evolution on this model
    best = run_evo(ngen=50, pop_size=50)

    body_genes = np.array(best[:192], dtype=np.float32)
    type_p_genes_b = body_genes[0:64]
    conn_p_genes_b = body_genes[64:128]
    rot_p_genes_b  = body_genes[128:192]

    genotype_b = [
        type_p_genes_b,
        conn_p_genes_b,
        rot_p_genes_b,
    ]

    ctrl_genes = np.array(best[192:], dtype=np.float32)
    
    nde = NeuralDevelopmentalEncoding(number_of_modules=NUM_OF_MODULES)
    p_matrices_b = nde.forward(genotype_b)

    # Decode the high-probability graph
    hpd = HighProbabilityDecoder(NUM_OF_MODULES)
    robot_graph_b: DiGraph[Any] = hpd.probability_matrices_to_graph(
        p_matrices_b[0],
        p_matrices_b[1],
        p_matrices_b[2],
    )

    core = construct_mjspec_from_graph(robot_graph_b)

    mujoco_type_to_find = mj.mjtObj.mjOBJ_GEOM
    name_to_bind = "core"
    tracker = Tracker(
        mujoco_obj_to_find=mujoco_type_to_find,
        name_to_bind=name_to_bind,
    )
    
    ctrl = Controller(
        controller_callback_function=make_nn_controller(ctrl_genes),
        tracker=tracker,
    )

    # robot_spec, ctrl_genes = rebuild_robot_from_genotype(best)
    # tracker = Tracker(mj.mjtObj.mjOBJ_GEOM, "core")
    # ctrl = Controller(make_nn_controller(ctrl_genes), tracker)
    # experiment(robot=robot_spec, controller=ctrl, mode="simple")
    # fitness_simple = fitness_function(tracker.history["xpos"][0])
    # print("Fitness (simple):", fitness_simple)

    # # --- Run again in 'launcher' mode (visualization)
    # robot_spec, ctrl_genes = rebuild_robot_from_genotype(best)
    # tracker = Tracker(mj.mjtObj.mjOBJ_GEOM, "core")
    # ctrl = Controller(make_nn_controller(ctrl_genes), tracker)
    # experiment(robot=robot_spec, controller=ctrl, mode="launcher")

    # experiment(robot=core, controller=ctrl, mode="simple")
    # fitness_simple = fitness_function(tracker.history["xpos"][0])

    experiment(robot=core, controller=ctrl, mode="launcher")


    show_xpos_history(tracker.history["xpos"][0])
    fitness_launcher = fitness_function(tracker.history["xpos"][0])

    print("launcher:", fitness_launcher)
    #msg = f"Fitness of generated robot: {fitness}"
    #console.log(msg)


if __name__ == "__main__":
    main()
