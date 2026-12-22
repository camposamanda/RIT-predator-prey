# libraries
import numpy as np
from scipy.integrate import odeint
from p_tqdm import p_map
from pathlib import Path
import argparse
from functools import partial

# model
def RM_FS_K_red_log10(t, y, r, a, b, m, Rh, ep, s, max_delta_value):

    # transform the original initial conditions in exp
    y_orig = np.exp(y) 
    
    # Continuous environmental degradation profile
    delta = min(s * t, max_delta_value)
    K = max(1.0 - delta, 1e-9)

    # Smooth continuous vector field (no jump discontinuities)
    dy0 = r - (r * y_orig[0] / K) - (a * y_orig[1]) / (Rh + y_orig[0])
    dy1 = ep * (((b * a * y_orig[0]) / (Rh + y_orig[0])) - m)
    dy2 = s if delta < max_delta_value else 0.0
        
    return np.array([dy0, dy1, dy2])

def find_delta_max(delta_min, delta_max, epsilon_speed, ext_threshold, atol = 1e-3):
    """
        This function returns the minimum value of delta that causes
        the system to collapse due to RIT. This is an optimization problem.

        Parameters
        ----------
        delta_min : float
            The minimum value of delta.
            ASSUMES THAT THE SYSTEM DOES NOT COLLAPSE
            AT THIS VALUE OF DELTA.

        delta_max : float
            The maximum value of delta.
            ASSUMES THAT THE SYSTEM COLLAPSES
            AT THIS VALUE OF DELTA.

        epsilon_speed : tuple
            The tuple containing the values of epsilon and the decay speed.

        ext_threshold : float
            The extinction threshold.

        atol : float
            The absolute tolerance for the 
            difference between delta_max and delta_min.
            If the difference is less than this value,
            the mean value is returned as the critical value.
           
            The default value is 1e-3.

        Returns
        -------
        float
        The minimum value of delta that causes the system to collapse.
    """

    xmean = (delta_min + delta_max)/2

    if abs(delta_max - delta_min) < atol:
        return xmean
    
    # collapse is a TRUE/FALSE object
    collapse = parallel_is_collapse(xmean, epsilon_speed, ext_threshold=ext_threshold)

    if collapse: 
        # if collapse = TRUE, 
        # then the critical value is between delta_min and xmean
        return find_delta_max(delta_min=delta_min,
                              delta_max=xmean, 
                              epsilon_speed=epsilon_speed,
                              ext_threshold=ext_threshold)
    else: 
        # if collapse = FALSE, 
        # then the critical value is between xmean and delta_max
        return find_delta_max(delta_min=xmean, 
                              delta_max=delta_max, 
                              epsilon_speed=epsilon_speed,
                              ext_threshold=ext_threshold)


def call_find_delta_max(epsilon_speed,
                        ext_threshold,
                        min_delta_max = 0.,
                        max_delta_max = (0.704-(1/1000000))):
    """
        This function returns the minimum value of delta that causes
        the system to collapse.

        Parameters
        ----------
        epsilon_speed : tuple
            The tuple containing the values of epsilon and the decay speed.
        
        min_delta_max : float
            The minimum value of delta.
            The default value is 0.
        
        max_delta_max : float
            The maximum value of delta.
            The default value is 0.702-(1/1000000).

        ext_threshold : float
            The extinction threshold.

        Returns
        -------
        float
            The minimum value of delta that causes the system to collapse.
    """

    # TEST COLLAPSE AT THE MAXIMUM VALUE OF DELTA
    collapse = parallel_is_collapse(max_delta=max_delta_max, 
                                    epsilon_speed=epsilon_speed,
                                    ext_threshold=ext_threshold)
    
    if not collapse:
        return None

    return find_delta_max(delta_min = min_delta_max,
                          delta_max = max_delta_max,
                          epsilon_speed = epsilon_speed,
                          ext_threshold = ext_threshold)



def is_collapse(resource_time_series, ext_threshold):
    """
        This function returns True if the resource population
        collapses to 0, and False otherwise.

        Parameters
        ----------
        temporal_evolution : array
            The temporal evolution of the resource population.
        ext_threshold : float
            The extinction threshold.

        Returns
        -------
        bool
            True if the resource population crosses 
            the extinction threshold, False otherwise.
    """
    return np.any(resource_time_series <= ext_threshold)


def parallel_is_collapse(max_delta, 
                         epsilon_speed,
                         ext_threshold = 1e-3,
                         model=RM_FS_K_red_log10,
                         resource=np.log(0.288),
                         consumer=np.log(0.410112),
                         X_0=0.0
                         ):
    
    ep, speed = epsilon_speed
    
    # time adjustment due to rate

    upper_time_bound = 0.
    if speed > 0.:    
        upper_time_bound = (0.704 / speed)
        upper_time_bound = (upper_time_bound * 1.1) 
    
    upper_time_bound = max(1000., upper_time_bound)
    
    t = np.arange(0, upper_time_bound, 0.1)

    y0 = np.array([resource, consumer, X_0]) 

    pars = (40, 50, 0.01, 0.2, 0.432, ep, speed, max_delta) 
            
    y_series = odeint(func=model, 
                      y0=y0, 
                      t=t, 
                      args=pars, 
                      hmax=0.1, 
                      mxstep=10000, 
                      tfirst=True)
    
    # transform the populations back to the original scale
    y_series2 = np.exp(y_series)
    y_series2[:,2] = y_series[:, 2]
    y_series2[:, 0][y_series2[:, 0] <= ext_threshold] = 0.0
    y_series2[:, 1][y_series2[:, 1] <= ext_threshold] = 0.0


    return is_collapse(y_series2[:,0], ext_threshold=ext_threshold)

def run_all_my_simulations(collapse_threshold):

    # Generating the combinations of epsilon and speed values
    number_of_points = 100

    # Define the length of ep
    ep = np.geomspace(0.001, 1, number_of_points)

    # Define the length of speed
    speed = [0.0]
    speed.extend(np.geomspace(0.000001, 0.1, number_of_points - 1))

    # Build (epsilon, speed) pairs
    ep_speed_list = [(ep[i], speed[j]) for i in range(len(ep)) for j in range(len(speed))]

    # Run parallel simulations
    worker = partial(call_find_delta_max, ext_threshold=collapse_threshold)
    res = p_map(worker, ep_speed_list)

    # Keep pairs list matching your output format
    pairs = ep_speed_list

    # Create target directory using formatted float string
    threshold_dir = f"{collapse_threshold:.7f}"
    out_dir = Path("output_files") / threshold_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    outputs = {
        "speed.txt": speed,
        "ep.txt": ep,
        "res.txt": res,
        "pairs.txt": pairs,
    }

    for filename, items in outputs.items():
        with (out_dir / filename).open("w", encoding="utf-8") as f:
            for item in items:
                f.write(f"{item}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run simulations for a given collapse threshold."
    )
    parser.add_argument(
        "--collapse-threshold",
        type=float,
        required=True,
        help="Extinction / collapse threshold value (float).",
    )
    args = parser.parse_args()
    run_all_my_simulations(args.collapse_threshold)
