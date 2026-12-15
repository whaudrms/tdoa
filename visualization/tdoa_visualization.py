"""TDOA localization plotting utilities."""

from collections import deque

import numpy as np


def tdoa_grids(sensors, lower, upper, resolution=500):
    """Grid (xx, yy) and range difference |p - s_i| - |p - s_0| for each non-reference sensor."""
    xx, yy = np.meshgrid(np.linspace(lower[0], upper[0], resolution),
                         np.linspace(lower[1], upper[1], resolution))
    reference_distance = np.hypot(xx - sensors[0, 0], yy - sensors[0, 1])
    differences = [np.hypot(xx - x, yy - y) - reference_distance for x, y in sensors[1:]]
    return xx, yy, differences


def draw_tdoa_contours(ax, grids, tdoa, c, colors):
    """Draw each measured TDOA hyperbola. Returns (pair index, contour set) for drawn pairs."""
    xx, yy, differences = grids
    drawn = []
    for i, (difference, delay) in enumerate(zip(differences, tdoa), start=1):
        level = c * delay
        if difference.min() < level < difference.max():
            color = colors[(i - 1) % len(colors)]
            drawn.append((i, ax.contour(xx, yy, difference, levels=[level], colors=[color],
                                        linewidths=1.5, linestyles='solid')))
    return drawn


def visualize_tdoa(sensors, true_pos, estimated_pos, tdoa, c, output=None,
                   show=True, close=True, labels=None):
    """Plot sensor geometry, measured TDOA contours, and localization error."""
    import matplotlib.pyplot as plt

    if labels is None:
        labels = [f'rx{i}' for i in range(len(sensors))]

    fig, (ax, time_ax) = plt.subplots(1, 2, figsize=(12, 5),
                                    constrained_layout=True)
    # Include the estimate even when it lies far outside the sensor geometry.
    points = np.vstack((sensors, estimated_pos))
    if true_pos is not None:
        points = np.vstack((points, true_pos))
    lower, upper = points.min(axis=0), points.max(axis=0)
    margin = max(np.max(upper - lower) * 0.35, 0.05)
    lower, upper = lower - margin, upper + margin
    colors = plt.get_cmap('tab10').colors
    for i, _ in draw_tdoa_contours(ax, tdoa_grids(sensors, lower, upper), tdoa, c, colors):
        ax.plot([], [], color=colors[(i - 1) % len(colors)], label=f'{labels[i]} - {labels[0]} TDOA')

    ax.scatter(sensors[:, 0], sensors[:, 1], marker='^', s=90,
               color='black', label='Sensors', zorder=4)
    for i, (x, y) in enumerate(sensors):
        ax.annotate(labels[i] + (' (reference)' if i == 0 else ''),
                    (x, y), xytext=(6, 8), textcoords='offset points')
    title = 'TDOA localization'
    if true_pos is not None:
        ax.scatter(*true_pos, marker='*', s=180, color='green',
                   label='True source', zorder=5)
        ax.plot([true_pos[0], estimated_pos[0]],
                [true_pos[1], estimated_pos[1]], '--', color='red', alpha=0.6)
        error = np.linalg.norm(true_pos - estimated_pos)
        title += f' (error: {error:.6f} m)'
    ax.scatter(*estimated_pos, marker='x', s=100, linewidths=2,
               color='red', label='Estimated position', zorder=6)
    if np.any(np.asarray(estimated_pos) < lower) or np.any(np.asarray(estimated_pos) > upper):
        ax.text(0.02, 0.02,
                f'Estimate outside view: ({estimated_pos[0]:.3f}, {estimated_pos[1]:.3f}) m',
                transform=ax.transAxes, fontsize=8, color='red',
                bbox=dict(facecolor='white', alpha=0.85, edgecolor='none'))
    ax.set(title=title,
           xlabel='X [m]', ylabel='Y [m]',
           xlim=(lower[0], upper[0]), ylim=(lower[1], upper[1]))
    ax.set_aspect('equal', adjustable='box')
    ax.grid(alpha=0.25)
    ax.legend(loc='best', fontsize=8)

    reference_label = labels[0]
    labels = [f'{labels[i]} - {reference_label}' for i in range(1, len(sensors))]
    delays_ms = tdoa * 1000
    time_ax.bar(labels, delays_ms,
                color=[colors[i % len(colors)] for i in range(len(tdoa))])
    time_ax.axhline(0, color='black', linewidth=0.8)
    time_ax.set(title=f'Localization time difference relative to {reference_label}',
                xlabel='Sensor pair', ylabel='TDOA [ms]')
    time_ax.grid(axis='y', alpha=0.25)
    time_ax.margins(y=0.2)
    for i, delay in enumerate(delays_ms):
        time_ax.annotate(f'{delay:.4f}', (i, delay),
                         xytext=(0, 5 if delay >= 0 else -5),
                         textcoords='offset points', ha='center',
                         va='bottom' if delay >= 0 else 'top')
    if output:
        fig.savefig(output, dpi=160)
        print(f'\nVisualization saved to: {output}')
    if show:
        plt.show()
    if close:
        plt.close(fig)
    return fig


class PositionPlot:
    """Sensor plane updated per frame: TDOA hyperbolas, current estimate and recent estimates.

    The view is fixed around the sensors so successive frames are comparable.
    view_points: extra (n, 2) points the fixed view must include, e.g. the range of
    estimates when the true position is unknown.
    targets: (n, 2) candidate positions drawn as green stars only (no error line).
    tdoa passed to update() is the localization TDOA (already halved for round-trip).
    """

    def __init__(self, sensors, labels, c, trail=30, interactive=True, resolution=300,
                 true_position=None, view_points=None, targets=None):
        import matplotlib.pyplot as plt
        self.plt = plt
        if interactive:
            plt.ion()
        self.sensors = np.asarray(sensors, dtype=float)
        self.labels = list(labels)
        self.c = c
        self.true_position = None if true_position is None else np.asarray(true_position, float)
        self.targets = None if targets is None else np.asarray(targets, float).reshape(-1, 2)
        points = [self.sensors]
        if self.true_position is not None:
            points.append(self.true_position.reshape(1, 2))
        if self.targets is not None:
            points.append(self.targets)
        if view_points is not None:
            points.append(np.asarray(view_points, dtype=float).reshape(-1, 2))
        points = np.vstack(points)
        lower, upper = points.min(axis=0), points.max(axis=0)
        margin = max(np.max(upper - lower) * 0.5, 0.1)
        self.lower, self.upper = lower - margin, upper + margin
        self.grids = tdoa_grids(self.sensors, self.lower, self.upper, resolution)
        self.colors = plt.get_cmap('tab10').colors
        self.contours = []
        self.recent = deque(maxlen=max(trail, 0))  # 0: no previous estimates

        self.fig, ax = plt.subplots(figsize=(7, 6.5), constrained_layout=True)
        self.ax = ax
        self.pair_legend = [ax.plot([], [], color=self.colors[(i - 1) % len(self.colors)],
                                    label=f'{labels[i]} - {labels[0]} TDOA')[0]
                            for i in range(1, len(self.sensors))]
        ax.scatter(self.sensors[:, 0], self.sensors[:, 1], marker='^', s=90,
                   color='black', label='Sensors', zorder=4)
        for i, (x, y) in enumerate(self.sensors):
            ax.annotate(labels[i] + (' (reference)' if i == 0 else ''),
                        (x, y), xytext=(6, 8), textcoords='offset points')
        empty = np.empty((0, 2))
        self.error_line = ax.plot([], [], '--', color='red', alpha=0.6)[0]
        if self.true_position is not None:
            ax.scatter(*self.true_position, marker='*', s=180, color='green',
                       label='True position', zorder=5)
        if self.targets is not None:
            ax.scatter(self.targets[:, 0], self.targets[:, 1], marker='*', s=180,
                       color='green', label=f'Targets ({len(self.targets)}, no error)', zorder=5)
        self.trail = ax.scatter(empty[:, 0], empty[:, 1], s=18, color='red', alpha=0.3,
                                label='Previous estimates' if trail > 0 else None, zorder=5)
        self.current = ax.scatter(empty[:, 0], empty[:, 1], marker='x', s=110, linewidths=2,
                                  color='red', label='Estimated position', zorder=6)
        self.note = ax.text(0.02, 0.02, '', transform=ax.transAxes, fontsize=8, color='red',
                            bbox=dict(facecolor='white', alpha=0.85, edgecolor='none'))
        ax.set(xlabel='X [m]', ylabel='Y [m]',
               xlim=(self.lower[0], self.upper[0]), ylim=(self.lower[1], self.upper[1]))
        ax.set_aspect('equal', adjustable='box')
        ax.grid(alpha=0.25)
        ax.legend(loc='upper right', fontsize=8)

    def _clear_contours(self):
        for _, contour in self.contours:
            for collection in contour.collections:
                collection.remove()
        self.contours = []

    def _outside(self, position):
        return np.any(position < self.lower) or np.any(position > self.upper)

    def update(self, tdoa=None, position=None, title=''):
        """tdoa/position None: clear the hyperbolas / current marker but keep previous estimates."""
        self._clear_contours()
        notes = []
        if tdoa is not None:
            self.contours = draw_tdoa_contours(self.ax, self.grids, tdoa, self.c, self.colors)
            notes = self._missing_pairs(tdoa)
        self._connect_truth(position)
        if position is None:
            self.current.set_offsets(np.empty((0, 2)))
        else:
            position = np.asarray(position, dtype=float)
            self.current.set_offsets(position[None, :])
            if self._outside(position):
                notes.append(f'Estimate outside view: ({position[0]:.3f}, {position[1]:.3f}) m')
            previous = np.array(self.recent) if self.recent else np.empty((0, 2))
            self.trail.set_offsets(previous)
            self.recent.append(position)
        self._set_note('\n'.join(notes))
        self.ax.set_title(title)
        self.fig.canvas.draw_idle()

    def _missing_pairs(self, tdoa):
        """Why a pair has no hyperbola: |range difference| > sensor spacing is physically impossible."""
        drawn = {i for i, _ in self.contours}
        notes = []
        for i, delay in enumerate(tdoa, start=1):
            if i in drawn:
                continue
            pair = f'{self.labels[i]} - {self.labels[0]}'
            difference = self.c * delay
            spacing = np.linalg.norm(self.sensors[i] - self.sensors[0])
            if abs(difference) >= spacing:
                notes.append(f'{pair}: |range diff| {abs(difference) * 1e3:.0f} mm '
                             f'> spacing {spacing * 1e3:.0f} mm (impossible)')
            else:
                notes.append(f'{pair}: hyperbola outside view')
        return notes

    def _connect_truth(self, position):
        """Dashed line from the true position to the estimate, as in visualize_tdoa."""
        if self.true_position is None or position is None:
            self.error_line.set_data([], [])
        else:
            self.error_line.set_data([self.true_position[0], position[0]],
                                     [self.true_position[1], position[1]])

    def _set_note(self, text):
        self.note.set_text(text)
        self.note.set_visible(bool(text))

    def show_all(self, positions, title=''):
        """Every estimate as a faint point plus the median position."""
        self._clear_contours()
        positions = np.asarray(positions, dtype=float).reshape(-1, 2)
        self.trail.set_offsets(positions)
        self.trail.set_label('Estimates')
        note = ''
        if len(positions):
            median = np.median(positions, axis=0)
            self.current.set_offsets(median[None, :])
            label = f'Median ({median[0]:.4f}, {median[1]:.4f}) m'
            if self.true_position is not None:
                errors = np.linalg.norm(positions - self.true_position, axis=1)
                label += (f', error {np.linalg.norm(median - self.true_position) * 1e3:.1f} mm'
                          f'\nPer-frame error: median {np.median(errors) * 1e3:.1f} mm, '
                          f'RMS {np.sqrt(np.mean(errors ** 2)) * 1e3:.1f} mm')
            self.current.set_label(label)
            self._connect_truth(median)
            outside = np.count_nonzero([self._outside(p) for p in positions])
            if outside:
                note = f'{outside}/{len(positions)} estimates outside view'
        self._set_note(note)
        for line in self.pair_legend:  # no hyperbolas in this view
            line.set_label('_nolegend_')
        self.ax.legend(loc='upper right', fontsize=8)
        self.ax.set_title(title)
        self.fig.canvas.draw_idle()

    def pause(self):
        self.plt.pause(0.001)

    def is_open(self):
        return self.plt.fignum_exists(self.fig.number)
