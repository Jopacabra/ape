import gc

import numpy as np
import matplotlib.lines as mlines
import matplotlib.colors as mcolors
from matplotlib import colormaps as mcm
import matplotlib.patches as mpatches
import pythia8
from matplotlib import pyplot as plt

import hard_particles
import config

id_color_dict = {21: "yellowgreen",
                 22: "m",
                 23: "orchid",
                 24: "fuchsia",
                 1: "black",
                 2: "black",
                 3: "black",
                 -1: "dimgrey",
                 -2: "dimgrey",
                 -3: "dimgrey",
                 2212: "crimson",
                 2112: "grey"}

def select_backend(show):
    """
    Call once, before the first plot. To show plots, matplotlib needs a backend with windows: raises RuntimeError without one, e.g.
    without a display. Only to save them, it gets the one without windows, which also works in worker processes.
    """
    if not show:
        plt.switch_backend("agg")
    elif plt.get_backend().lower() in ("agg", "cairo", "pdf", "pgf", "ps", "svg", "template"):
        raise RuntimeError(f"Plots cannot be shown: matplotlib found no display or window toolkit (backend {plt.get_backend()}). "
                           "Save them instead (--save-plots, mode.PLOTS.SAVE).")


def event_figure(plot, hard_event, hadrons, plasma_object):
    """The figure of one of run_setup.PLOTS for an evolved hard event. hadrons: a Pythia event, or None."""
    if plot == "2D":
        return plot_parton_hadron(hard_event=hard_event, hadrons=hadrons, plasma_object=plasma_object, rap_max=1.5)
    return plot_trajectories(hard_event, z_axis={"3Dz": "z", "3Detas": "etas"}[plot], rap_max=None)


def plot_event(hard_event, hadrons, plasma_object, title, show=(), save=None):
    """
    Save plots of a hard event, then show plots of it, all at once, and wait until their windows are closed.
    show: names of run_setup.PLOTS. save: {name: path}, with paths from run_setup.RunDirectory.reserve_plot.
    """
    save = save or {}
    try:
        for plot in dict.fromkeys((*save, *show)):
            fig = event_figure(plot, hard_event, hadrons, plasma_object)
            if plot in save:
                fig.set_frameon(True)  # else the background of the image is transparent
                fig.savefig(save[plot], facecolor="white")
            if plot in show:
                fig.canvas.manager.set_window_title(f"{title}, {plot}")
            else:
                plt.close(fig)
        if show:
            plt.show(block=True)
    finally:
        plt.close("all")  # pyplot keeps every figure until it is closed
        fig = None
        gc.collect()  # here, in the main thread: windows must not be deleted by the garbage collection of another one
        for path in save.values():
            if path.exists() and path.stat().st_size == 0:
                path.unlink()  # reserved, but the plot failed


def plot_path(ax, particle, *coordinates, color, zorder=2):
    """
    Line along the recorded positions of a parton. If it thermalized, an X where it did, and from there on a dotted line to where the
    medium ended: it moved with the fluid in between, and only the end of that is recorded (parton_evolution.thermalize).
    """
    n = len(coordinates[0]) - 1 if particle.thermalized else len(coordinates[0])
    ax.plot(*(c[:n] for c in coordinates), lw=1.5, alpha=0.9, color=color, zorder=zorder)
    if particle.thermalized:
        ax.plot(*(c[n - 1:] for c in coordinates), lw=2.0, ls=":", alpha=1.0, color=color, zorder=zorder)
        ax.plot(*(c[n - 1:n] for c in coordinates), lw=0, marker="x", markersize=8, alpha=0.9, color=color, zorder=zorder + 0.9)


def plot_trajectories(hard_event : hard_particles.EventRecord, *, z_axis: str = "etas", color_by: str | None = "id", rap_max=1.0) -> plt.Figure:
    """
    2D or 3D line plot of all Particle trajectories in this EventRecord. Returns the figure, not shown yet.

    Assumes each particle has:
      - history: list of (t, x, y, etas, px, py, pz)
      - id: PDG id (optional, for coloring/legend)

    Parameters
    ----------
    hard_event : hard_particles.EventRecord to plot trajectories from.
    z_axis : {"etas", "t", "z", None}
        Which quantity to use as the Z axis.
        NOTE: if z_axis == "z", we plot z = t * sinh(etas) in fm
              if z_axis == "etas", we plot z = etas.
              if z_axis == "t", we plot z = t.
        NOTE: If z_axis ==
    color_by : {"id", None}
        If "id", color trajectories by particle id (categorical colormap).
    """

    col_index = {"t": 0, "x": 1, "y": 2, "z": 3}
    if z_axis not in ("etas", "t", "z", None):
        raise ValueError("z_axis must be 'etas', 't', 'z', or None for 2D")

    fig = plt.figure(figsize=(7, 7))
    if z_axis is None:
        ax = fig.add_subplot(111)
    else:
        ax = fig.add_subplot(111, projection="3d")

    # Fix aspect ratio.
    ax.set_aspect("equal")

    # Get colormap of appropriate size
    ids = np.array([])
    for p in hard_event.particles:
        if rap_max is not None and np.abs(p.rap) > rap_max:
            continue
        ids = np.append(ids, p.id)
    uniq_ids = np.unique(ids)
    cmap = plt.get_cmap("tab20", max(len(uniq_ids), 1))

    any_plotted = False
    id_to_color = {}
    j = 0
    for idx, p in enumerate(hard_event.particles):
        hist = getattr(p, "history", None)
        if p.status < 0:
            continue
        if not hist:
            continue
        if rap_max is not None and np.abs(p.rap) > rap_max:
            continue

        # Get color
        pid = p.id
        try:
            id_to_color[pid] = id_color_dict[int(pid)]
        except:
            id_to_color[pid] = cmap(j)
            j += 1

        traj = np.asarray(hist, dtype=float)
        if traj.ndim != 2 or traj.shape[1] < 4:
            raise ValueError(f"Particle {idx} has unexpected history shape: {traj.shape}")

        t = traj[:, col_index["t"]]
        x = traj[:, col_index["x"]]
        y = traj[:, col_index["y"]]
        if z_axis == "z":
            z = traj[:, col_index["z"]]  # z [fm] proxy
            z_label = "z [fm]"
        elif z_axis == "etas":
            numer = traj[:, col_index["t"]] + traj[:, col_index["z"]]
            denom = traj[:, col_index["t"]] - traj[:, col_index["z"]]
            z = np.array([hard_particles._safe_rapidity(*values) for values in zip(numer, denom, traj[:, col_index["z"]])])
            z[~np.isfinite(z)] = np.nan  # on the light cone: left out
            z_label = "etas"
        elif z_axis == "t":
            z = t
            z_label = "t [fm]"
        else:
            z = None
            z_label = None

        pid = getattr(p, "id", None)
        if color_by == "id":
            color = id_to_color.get(pid, None)
        else:
            color = None

        if z is None:
            plot_path(ax, p, x, y, color=color)
        else:
            plot_path(ax, p, x, y, z, color=color)
            ax.set_zlabel(z_label)

            ax.plot(x[0], y[0], z[0], lw=0, marker="o", markersize=4, alpha=0.9, color="k")
        any_plotted = True

    ax.set_xlabel("x [fm]")
    ax.set_ylabel("y [fm]")

    title = "Particle trajectories"
    if getattr(hard_event, "event_id", None) is not None:
        title += f" (event_id={hard_event.event_id})"
    ax.set_title(title)

    if not any_plotted:
        ax.text(0.05, 0.95, "No trajectories to plot (empty history).", transform=ax.transAxes)

    if color_by == "id" and len(id_to_color) <= 12:

        if z_axis is None:
            handles = [
                mlines.Line2D([], [], color=c, lw=2, label=f"id={pid}")
                for pid, c in id_to_color.items()
            ]
            ax.legend(handles=handles, loc="best")
        else:
            handles = [
                mlines.Line2D([], [], color=c, lw=2, label=f"id={pid}")
                for pid, c in id_to_color.items()
            ]
            ax.legend(handles=handles, loc="best")

    plt.tight_layout()
    return fig


def plot_parton_hadron(hard_event: hard_particles.EventRecord, hadrons: pythia8.Event,
                       rap_max=1.0, N=80, max_height=3,
                       plasma_object=None, hydro_resolution=60, hydro_vel_resolution=20,
                       hydro_alpha=0.5, hydro_temp=True, hydro_flow=True):
    """
    Plot a 2D faux-collider view for the event in the xy-plane. Returns the figure, not shown yet.

    Params:
        hard_event       : APE event record object -- holds particle trajectory information
        hadrons          : Pythia event object -- holds hadron information for calorimeter plots
        rap_max          : Maximum rapidity to plot. Can be None for no cut. (default: 1.0)
        plasma_object    : Optional plasma.plasma instance. If provided, temperature and/or
                           flow are rendered behind the trajectories at z = 0 and lab time
                           t = sqrt((x - x0)^2 + (y - y0)^2), with (x0, y0) = (hard_event.event_x0,
                           hard_event.event_y0) the hard scattering: about what its partons see when they
                           get there. Before the medium's tau0 as at tau0, after its tauf as at tauf.
        hydro_resolution : Number of grid points per side for the temperature background. (default: 60)
        hydro_vel_resolution : Number of grid points per side for the quiver flow overlay. (default: 20)
        hydro_alpha      : Opacity of the hydro background layer. (default: 0.5)
        hydro_temp       : Whether to plot the temperature background. (default: True)
        hydro_flow       : Whether to plot the flow velocity quiver. (default: True)
    """
    # Create figure
    fig = plt.figure(figsize=(20, 20), frameon=False)

    # The polar calorimeter axis and the Cartesian one fill the same rectangle, and get the same limits below: a point has the
    # same place in both, also when the window is resized.
    both = [0, 0, 1, 1]
    if hadrons is not None:
        paxis = fig.add_axes(both, polar=True, frameon=False)
        paxis.grid(False)

    ################
    # Trajectories #
    ################
    if hard_event is not None:
        # Create axis
        axis = fig.add_axes(both, frameon=False) if hadrons is not None else fig.add_subplot(111, frameon=False)
        axis.grid(False)

        # Collect parton plot info and coloring
        col_index = {"tau": 0, "x": 1, "y": 2, "etas": 3}

        # Fix aspect ratio.
        axis.set_aspect("equal")

        # Categorical coloring by particle id
        ids = np.array([])
        for p in hard_event.particles:
            if rap_max is not None and np.abs(p.rap) > rap_max:
                continue
            ids = np.append(ids, p.id)
        uniq_ids = np.unique(ids)
        cmap = plt.get_cmap("tab20", max(len(uniq_ids), 1))

        # Iterate over particles and find rmax, the largest distance from the hard scattering that a trajectory reaches. Without partons
        # that were never propagated: they form outside of the medium, up to very far from it
        rmax = 0
        any_plotted = False
        for idx, p in enumerate(hard_event.particles):
            hist = getattr(p, "history", None)
            if not hist:
                continue

            if rap_max is not None and np.abs(p.rap) > rap_max:
                continue

            traj = np.asarray(hist, dtype=float)
            if traj.ndim != 2 or traj.shape[1] < 4:
                raise ValueError(f"Particle {idx} has unexpected history shape: {traj.shape}")

            x = np.array(traj[:, col_index["x"]]) - hard_event.event_x0  # as they are drawn
            y = np.array(traj[:, col_index["y"]]) - hard_event.event_y0
            if len(traj) > 1:
                rmax = max(rmax, np.max(np.hypot(x, y)))
        rmax = rmax or 1.0  # no trajectories

        ##########################
        # Hydro background layer #
        ##########################
        if plasma_object is not None and (hydro_temp or hydro_flow):
            cx = hard_event.event_x0
            cy = hard_event.event_y0
            t_switch = config.soft_transport.hydro.T_SWITCH

            half = max(rmax, 1.0)

            # Clip mask: a filled circle of radius `half` centred at the origin.
            # All hydro artists are clipped to this circle so nothing renders outside rmax.
            hydro_clip_circle = mpatches.Circle(
                (0, 0), half, transform=axis.transData
            )

            # Temperature grid (evaluated first; mask is reused for flow)
            xs_t = np.linspace(-half, half, hydro_resolution)
            ys_t = np.linspace(-half, half, hydro_resolution)
            Xg, Yg = np.meshgrid(xs_t, ys_t)  # shape (Ny, Nx)

            tau_g = np.sqrt(Xg ** 2 + Yg ** 2)  # Distance from the hard scattering. At z = 0, tau = t
            tau_g = np.clip(tau_g, plasma_object.tau0, plasma_object.tauf)

            pts_t = np.stack([tau_g,
                              Xg + cx,
                              Yg + cy,
                              np.zeros_like(Xg)], axis=-1)
            temp_vals = plasma_object.temp(pts_t)  # shape (Ny, Nx)

            # Mask: cells where T < T_SWITCH render as white / hidden
            cold_mask = temp_vals < t_switch

            if hydro_temp:
                temp_max = plasma_object.max_temp()

                # Build a "plasma" colormap that maps masked (cold) cells to white
                base_cmap = mcm["plasma"].copy()
                base_cmap.set_bad(color="white")

                temp_masked = np.ma.array(temp_vals, mask=cold_mask)

                num_levels = 15
                levels = np.linspace(t_switch, temp_max, num_levels)
                pcm = axis.contourf(
                    xs_t, ys_t, temp_masked,
                    levels=levels, extend="max",  # rounding can put the maximum above the last level
                    cmap=base_cmap,
                    norm=mcolors.Normalize(vmin=t_switch, vmax=temp_max),
                    alpha=hydro_alpha, zorder=0,
                )
                # Clip the entire contourf to the detector circle.
                # QuadContourSet.set_clip_path() propagates to all child artists
                # (collections were removed in Matplotlib 3.8).
                pcm.set_clip_path(hydro_clip_circle)
                # fig.colorbar(pcm, ax=axis, label="Temperature (GeV)",
                #              fraction=0.035, pad=0.02)

            # Flow quiver grid (coarser resolution)
            if hydro_flow:
                xs_v = np.linspace(-half, half, hydro_vel_resolution)
                ys_v = np.linspace(-half, half, hydro_vel_resolution)
                Xv, Yv = np.meshgrid(xs_v, ys_v)

                tau_v = np.sqrt(Xv ** 2 + Yv ** 2)
                tau_v = np.clip(tau_v, plasma_object.tau0, plasma_object.tauf)

                pts_v = np.stack([tau_v,
                                  Xv + cx,
                                  Yv + cy,
                                  np.zeros_like(Xv)], axis=-1)
                vx_vals = plasma_object.x_vel(pts_v)
                vy_vals = plasma_object.y_vel(pts_v)
                vmag = np.sqrt(vx_vals ** 2 + vy_vals ** 2)

                # Remap cold_mask onto the coarser quiver grid via nearest-neighbour
                # index lookup, then blank cold arrows with NaN so quiver skips them.
                xi = np.searchsorted(xs_t, xs_v).clip(0, hydro_resolution - 1)
                yi = np.searchsorted(ys_t, ys_v).clip(0, hydro_resolution - 1)
                cold_mask_v = cold_mask[np.ix_(yi, xi)]  # shape (Nv, Nv)

                vx_vals = np.where(cold_mask_v, np.nan, vx_vals)
                vy_vals = np.where(cold_mask_v, np.nan, vy_vals)
                vmag = np.where(cold_mask_v, np.nan, vmag)

                flow_cmap = mcm["cool"].copy()
                flow_cmap.set_bad(color="white")

                qv = axis.quiver(
                    Xv, Yv, vx_vals, vy_vals, vmag,
                    cmap=flow_cmap, norm=mcolors.Normalize(vmin=0, vmax=1),
                    alpha=hydro_alpha, zorder=0.5,
                    scale=None, pivot="mid",
                )
                qv.set_clip_path(hydro_clip_circle)
                # fig.colorbar(qv, ax=axis, label="Flow velocity (c)",
                #              fraction=0.035, pad=0.06)

        # Iterate over particles and plot
        id_to_color = {}
        j = 0
        for idx, p in enumerate(hard_event.particles):
            hist = getattr(p, "history", None)
            if p.status < 0:
                continue
            if not hist:
                continue
            if rap_max is not None and np.abs(p.rap) > rap_max:
                continue

            # Get color
            pid = p.id
            try:
                id_to_color[pid] = id_color_dict[int(pid)]
            except:
                id_to_color[pid] = cmap(j)
                j += 1

            traj = np.asarray(hist, dtype=float)
            if traj.ndim != 2 or traj.shape[1] < 4:
                raise ValueError(f"Particle {idx} has unexpected history shape: {traj.shape}")

            tau = np.array(traj[:, col_index["tau"]])
            x = np.array(traj[:, col_index["x"]]) - hard_event.event_x0
            y = np.array(traj[:, col_index["y"]]) - hard_event.event_y0

            pid = getattr(p, "id", None)
            color = id_to_color.get(pid, None)

            plot_path(axis, p, x, y, color=color)
            if np.hypot(x[0], y[0]) <= rmax:  # else it formed outside of the rings, and only its direction is shown
                axis.plot(x[0], y[0], lw=0, marker="o", markersize=4, alpha=0.9, color="k", zorder=2)
            any_plotted = True

            # Get momentum info and compute azimuthal position of detector interaction
            px = p.px
            py = p.py
            phi = np.arctan2(py, px)
            det_x = rmax * np.cos(phi)
            det_y = rmax * np.sin(phi)

            # Plot detector interaction: the final direction. A small x if it is that of a thermal momentum
            marker, size = ("x", 5) if p.thermalized else ("o", 8)
            axis.plot(det_x, det_y, marker, fillstyle="none", markersize=size, alpha=0.9, color=color, zorder=3.5 if p.thermalized else 2)

        if not any_plotted:
            axis.text(0, 0, "No trajectories to plot.", transform=axis.transAxes)

        # Plot hard scattering position -- at (0, 0) because we shifted everything by (hard_event.event_x0, hard_event.event_y0)
        axis.plot(0,0, lw=0, marker="*", markersize=8, alpha=0.9, color="k",
                  zorder=3)

        #################
        # Detector rings #
        #################
        # Two concentric rings at the trajectory boundary, spacing the parton
        # endpoint markers from the base of the calorimeter histogram bars.
        ring_gap = 0.15 * max_height  # gap between the two rings, in data units
        for r_ring in (rmax, rmax + ring_gap):
            ring = mpatches.Circle(
                (0, 0), r_ring,
                fill=False, edgecolor="black", linewidth=1.2,
                zorder=3, transform=axis.transData,
            )
            axis.add_patch(ring)

        if len(id_to_color) <= 12:
            handles = [
                mlines.Line2D([], [], color=c, lw=2, label=f"id={pid}")
                for pid, c in id_to_color.items()
            ]
            axis.legend(handles=handles, loc="best")

    ##################
    # "Calorimeters" #
    ##################
    if hadrons is not None:

        num_particles = hadrons.size()
        if hard_event is not None:
            bottom = rmax + ring_gap  # start bars at the outer detector ring
        else:
            bottom = 4

        weight_array = np.array([])  # Array for weight of particle
        phi_array = np.array([])  # Array for azimuthal coordinate of particle
        for i in range(num_particles):
            p = hadrons[i]
            if p.isFinal():  # Only record final state particles
                if np.abs(p.y()) < rap_max:   # Only record particles in rapidity range
                    phi_array = np.append(phi_array, np.mod(p.phi(), 2*np.pi))
                    weight_array = np.append(weight_array, p.pT())

        phi_bins = np.linspace(0.0, 2 * np.pi, N + 1)
        counts, _ = np.histogram(phi_array, bins=phi_bins, weights=weight_array)
        max_counts = np.amax(counts)
        if max_counts > 0:
            radii = (max_height / max_counts) * counts
        else:
            radii = np.zeros(counts.shape)
        width = (2 * np.pi) / N

        paxis.grid(False)
        bars = paxis.bar((phi_bins[0:-1] + phi_bins[1:]) / 2, radii, width=width, bottom=bottom)

        # Use custom colors and opacity
        for r, bar in zip(radii, bars):
            bar.set_facecolor(plt.cm.jet(r / 10.))
            bar.set_alpha(0.8)

    if hard_event is not None and hadrons is not None:
        # Align: the same limits, with room for the highest bar
        limit = 1.02 * (bottom + max_height)
        axis.set_xlim(-limit, limit)
        axis.set_ylim(-limit, limit)
        paxis.set_rlim(0, limit)

        # Remove all ticks
        axis.set_xticks([])
        axis.set_yticks([])
        paxis.set_xticks([])
        paxis.set_yticks([])

    return fig
