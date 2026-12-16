% =========================================================================
% TopoBelief MATLAB Paper-Grade Visualization Suite (EN / 中文)
% EN: Generates publication-ready trajectory, LOS clearance, ablation, and
%     latency analysis figures from exported TopoBelief .mat bundles.
% 中文：基于导出的 TopoBelief .mat 数据包绘制论文级轨迹、视线裕度、消融与延迟图。
% =========================================================================
%% visualize_topobelief_analysis.m
% TopoBelief / Topo-UNIQUE v2 - Publication-Grade MATLAB Visualization Suite
%
% Generates 4 high-resolution vector PDF + 300-DPI PNG figures from exported
% TopoBelief .mat datasets (produced by scripts/eval_closed_loop.py or
% scripts/export_matlab_dataset.py):
%   1. fig1_3d_trajectory_topology : 3D obstacles + UAV/Target trajectories + LOS rays
%   2. fig2_temporal_diagnostics   : LOS clearance, adaptive hysteresis, branch switch, speed/jitter
%   3. fig3_baseline_comparison    : Multi-method bar comparison & per-scenario TSR/VR heatmap
%   4. fig4_calibration_latency    : Reliability diagram (ECE) & per-module latency breakdown
%
% Usage in MATLAB:
%   >> visualize_topobelief_analysis('../outputs/eval_dat_bench.mat', 1);
%   >> visualize_topobelief_analysis();  % auto-loads latest .mat in ../outputs/

function visualize_topobelief_analysis(matPath, episodeIdx)
    thisDir = fileparts(mfilename('fullpath'));
    repoRoot = fileparts(thisDir);
    figDir = fullfile(thisDir, 'figures');
    if ~exist(figDir, 'dir')
        mkdir(figDir);
    end

    if nargin < 1 || isempty(matPath)
        cand = dir(fullfile(repoRoot, 'outputs', '*.mat'));
        if isempty(cand)
            error('No .mat dataset found in %s. Run scripts/eval_closed_loop.py first.', fullfile(repoRoot, 'outputs'));
        end
        matPath = fullfile(repoRoot, 'outputs', cand(1).name);
    end
    if nargin < 2 || isempty(episodeIdx)
        episodeIdx = 1;
    end

    fprintf('[MATLAB Viz] Loading %s (episode=%d)...\n', matPath, episodeIdx);
    data = load(matPath);

    % Academic colorblind-safe Okabe-Ito palette
    C.blue   = [0.00, 0.45, 0.70];
    C.orange = [0.85, 0.33, 0.10];
    C.green  = [0.00, 0.62, 0.45];
    C.purple = [0.58, 0.40, 0.74];
    C.gray   = [0.45, 0.48, 0.52];
    C.red    = [0.80, 0.16, 0.16];

    set(0, 'DefaultAxesFontName', 'Helvetica');
    set(0, 'DefaultAxesFontSize', 10);
    set(0, 'DefaultLineLineWidth', 1.6);

    %% --------------------------------------------------------------------
    % Figure 1: 3D Trajectory, Obstacles, Occlusion & LOS Rays
    % ---------------------------------------------------------------------
    if isfield(data, 'episodes') && ~isempty(data.episodes)
        ep = extract_episode(data.episodes, episodeIdx);
        f1 = figure('Color', 'w', 'Position', [80, 80, 920, 620]);
        hold on; grid on; axis equal; view(36, 26);

        % Draw 3D Obstacle Boxes [cx, cy, cz, hx, hy, hz]
        if isfield(ep, 'boxes') && ~isempty(ep.boxes)
            for b = 1:size(ep.boxes, 1)
                draw_box_3d(ep.boxes(b, :), [0.65, 0.68, 0.72], 0.35);
            end
        end
        % Draw 3D Obstacle Cylinders [cx, cy, cz, r, hh]
        if isfield(ep, 'cylinders') && ~isempty(ep.cylinders)
            for c = 1:size(ep.cylinders, 1)
                draw_cylinder_3d(ep.cylinders(c, :), [0.55, 0.62, 0.58], 0.38);
            end
        end

        pObs = ep.obs_pos;
        pTgt = ep.tgt_pos;
        vis = logical(ep.is_visible(:));
        T = size(pObs, 1);

        % LOS rays sampled every 3 steps
        rayStep = max(1, floor(T / 15));
        for k = 1:rayStep:T
            if vis(k)
                plot3([pObs(k,1), pTgt(k,1)], [pObs(k,2), pTgt(k,2)], [pObs(k,3), pTgt(k,3)], ...
                    '-', 'Color', [C.green, 0.35], 'LineWidth', 0.9, 'HandleVisibility', 'off');
            else
                plot3([pObs(k,1), pTgt(k,1)], [pObs(k,2), pTgt(k,2)], [pObs(k,3), pTgt(k,3)], ...
                    '--', 'Color', [C.red, 0.55], 'LineWidth', 1.0, 'HandleVisibility', 'off');
            end
        end

        hUav = plot3(pObs(:,1), pObs(:,2), pObs(:,3), '-', 'Color', C.blue, 'LineWidth', 2.4);
        hTgt = plot3(pTgt(:,1), pTgt(:,2), pTgt(:,3), '-', 'Color', C.orange, 'LineWidth', 2.2);
        scatter3(pObs(1,1), pObs(1,2), pObs(1,3), 70, C.blue, 'filled', 'MarkerEdgeColor', 'k');
        scatter3(pTgt(1,1), pTgt(1,2), pTgt(1,3), 70, C.orange, 'filled', 'MarkerEdgeColor', 'k');

        % Highlight strategic branch switches
        swIdx = find(diff(ep.best_cand(:)) ~= 0) + 1;
        if ~isempty(swIdx)
            hSw = scatter3(pObs(swIdx,1), pObs(swIdx,2), pObs(swIdx,3), 65, C.purple, 'd', 'filled', 'MarkerEdgeColor', 'k');
            legend([hUav, hTgt, hSw], {'Tracker UAV (TopoBelief)', 'Active Target', 'Branch Switch'}, 'Location', 'best');
        else
            legend([hUav, hTgt], {'Tracker UAV (TopoBelief)', 'Active Target'}, 'Location', 'best');
        end

        xlabel('X (m)'); ylabel('Y (m)'); zlabel('Z (m)');
        title(sprintf('3D Active Tracking Topology — %s (Ep %d)', strrep(char(ep.scenario), '_', ' '), ep.episode_id));
        export_fig(f1, fullfile(figDir, 'fig1_3d_trajectory_topology'));

        %% ----------------------------------------------------------------
        % Figure 2: Synchronized Temporal Diagnostics (4-Panel Dashboard)
        % -----------------------------------------------------------------
        f2 = figure('Color', 'w', 'Position', [100, 60, 960, 760]);
        t = ep.time_s(:);
        tl = tiledlayout(4, 1, 'TileSpacing', 'compact', 'Padding', 'compact');

        % Panel (a): GT vs Predicted LOS Clearance + Confidence Band
        nexttile; hold on; grid on;
        gtM = ep.gt_los(:);
        prM = ep.pred_los(:);
        conf = ep.pred_conf(:);
        unc = 0.35 * (1.0 - max(0, min(1, conf)));
        validIdx = ~isnan(prM);
        if any(validIdx)
            tv = t(validIdx);
            upper = prM(validIdx) + unc(validIdx);
            lower = prM(validIdx) - unc(validIdx);
            fill([tv; flipud(tv)], [upper; flipud(lower)], C.blue, 'FaceAlpha', 0.16, 'EdgeColor', 'none');
            plot(tv, prM(validIdx), '-', 'Color', C.blue, 'LineWidth', 1.8, 'DisplayName', 'Predicted LOS m(s)');
        end
        plot(t, gtM, '--', 'Color', C.orange, 'LineWidth', 1.5, 'DisplayName', 'GT Analytical LOS m(s)');
        yline(0.05, ':', 'Color', C.red, 'LineWidth', 1.2, 'DisplayName', 'Occlusion Threshold');
        ylabel('Clearance (m)');
        title('(a) 1-Lipschitz Topological LOS Clearance Prediction vs. Ground Truth');
        legend('Location', 'northeast', 'NumColumns', 3);

        % Panel (b): Occlusion Counter tau_occ & Adaptive Hysteresis lambda_hyst
        nexttile; hold on; grid on;
        yyaxis left
        stairs(t, ep.occluded_steps(:), 'Color', C.red, 'LineWidth', 1.6);
        ylabel('Occ. Steps \tau_{occ}');
        yyaxis right
        plot(t, ep.hysteresis_weight(:), '-', 'Color', C.purple, 'LineWidth', 1.8);
        ylabel('Hysteresis \lambda_{hyst}');
        title('(b) Occlusion-Adaptive Hysteresis Exponential Decay');

        % Panel (c): Branch Index & Visibility Ribbon
        nexttile; hold on; grid on;
        stairs(t, ep.best_cand(:), 'Color', C.blue, 'LineWidth', 1.7, 'DisplayName', 'Selected Branch');
        occSteps = find(~vis);
        if ~isempty(occSteps)
            scatter(t(occSteps), ep.best_cand(occSteps), 28, C.red, 'filled', 'DisplayName', 'Occluded Step');
        end
        ylabel('Branch ID');
        title('(c) Strategic Branch Selection & Occlusion Events');
        legend('Location', 'northeast');

        % Panel (d): UAV Speed & Control Jitter
        nexttile; hold on; grid on;
        speed = vecnorm(ep.obs_vel, 2, 2);
        dtStep = max(mean(diff(t)), 1e-3);
        accel = [0; vecnorm(diff(ep.obs_vel), 2, 2) / dtStep];
        plot(t, speed, '-', 'Color', C.green, 'LineWidth', 1.7, 'DisplayName', 'UAV Speed ||v|| (m/s)');
        plot(t, accel, '--', 'Color', C.gray, 'LineWidth', 1.3, 'DisplayName', 'Accel / Jitter Proxy (m/s^2)');
        xlabel('Time (s)'); ylabel('Kinematics');
        title('(d) Closed-Loop Execution Smoothness');
        legend('Location', 'northeast');
        title(tl, sprintf('Temporal Inference Diagnostics (%s)', strrep(char(ep.scenario), '_', ' ')));
        export_fig(f2, fullfile(figDir, 'fig2_temporal_diagnostics'));
    end

    %% --------------------------------------------------------------------
    % Figure 3: Per-Scenario Breakdown / Multi-Baseline Comparison
    % ---------------------------------------------------------------------
    f3 = figure('Color', 'w', 'Position', [120, 100, 920, 440]);
    tiledlayout(1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

    % Left: Per-scenario TSR & VR grouped bars
    nexttile; hold on; grid on;
    if isfield(data, 'per_scenario') && isstruct(data.per_scenario)
        scNames = fieldnames(data.per_scenario);
        nSc = numel(scNames);
        scTSR = zeros(nSc, 1);
        scVR = zeros(nSc, 1);
        for i = 1:nSc
            scTSR(i) = double(data.per_scenario.(scNames{i}).TSR);
            scVR(i)  = double(data.per_scenario.(scNames{i}).VR);
        end
        b = bar(categorical(strrep(scNames, '_', ' ')), [scTSR, scVR]);
        b(1).FaceColor = C.blue;
        b(2).FaceColor = C.green;
        ylim([0, 1.08]);
        ylabel('Score (0-1)');
        legend({'TSR', 'VR'}, 'Location', 'southoutside', 'Orientation', 'horizontal');
        title('Per-Archetype Tracking Performance');
    end

    % Right: Multi-run comparison if aggregated benchmark table exists
    nexttile; hold on; grid on;
    aggPath = fullfile(thisDir, 'results', 'topobelief_benchmark_data.mat');
    if exist(aggPath, 'file')
        agg = load(aggPath);
        tbl = agg.summaryTable;
        b2 = bar(categorical(tbl.Method), [tbl.TSR, tbl.VR, 1.0 - tbl.CR]);
        b2(1).FaceColor = C.blue;
        b2(2).FaceColor = C.green;
        b2(3).FaceColor = C.orange;
        ylim([0, 1.08]);
        ylabel('Metric');
        legend({'TSR', 'VR', 'Safety (1-CR)'}, 'Location', 'southoutside', 'Orientation', 'horizontal');
        title('Multi-Run / Baseline Benchmark Comparison');
    else
        s = data.summary;
        vals = [double(s.TSR), double(s.VR), 1.0 - double(s.CR), max(0, 1.0 - double(s.ECE))];
        b2 = bar(categorical({'TSR', 'VR', 'Safety', '1-ECE'}), vals, 'FaceColor', C.blue);
        ylim([0, 1.08]);
        ylabel('Normalized Score');
        title(sprintf('Overall Metrics (%s)', strrep(char(s.method_name), '_', ' ')));
    end
    export_fig(f3, fullfile(figDir, 'fig3_baseline_comparison'));

    %% --------------------------------------------------------------------
    % Figure 4: Calibration Reliability Diagram & Runtime Breakdown
    % ---------------------------------------------------------------------
    f4 = figure('Color', 'w', 'Position', [140, 120, 920, 420]);
    tiledlayout(1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

    % Left: Reliability Diagram
    nexttile; hold on; grid on;
    if isfield(data, 'calibration')
        cal = data.calibration;
        plot([0, 1], [0, 1], '--', 'Color', C.gray, 'LineWidth', 1.3, 'DisplayName', 'Ideal Calibration');
        valid = ~isnan(cal.bin_acc(:));
        if any(valid)
            bar(cal.bin_centers(valid), cal.bin_acc(valid), 0.75, ...
                'FaceColor', C.blue, 'FaceAlpha', 0.45, 'EdgeColor', C.blue, 'DisplayName', 'Empirical Accuracy');
            plot(cal.bin_conf(valid), cal.bin_acc(valid), '-o', 'Color', C.orange, 'LineWidth', 1.8, 'DisplayName', 'Reliability Curve');
        end
        xlim([0, 1]); ylim([0, 1]);
        xlabel('Predicted Visibility Confidence');
        ylabel('Empirical Visibility Frequency');
        title(sprintf('Reliability Diagram (ECE = %.3f)', double(data.summary.ECE)));
        legend('Location', 'northwest');
    end

    % Right: Per-Module Latency Stacked Bar across Episodes
    nexttile; hold on; grid on;
    if isfield(data, 'episodes') && ~isempty(data.episodes)
        nEp = numel(data.episodes);
        encMean = zeros(nEp, 1);
        flwMean = zeros(nEp, 1);
        plnMean = zeros(nEp, 1);
        for i = 1:nEp
            epI = extract_episode(data.episodes, i);
            encMean(i) = mean(epI.encode_ms(:));
            flwMean(i) = mean(epI.flow_ms(:));
            plnMean(i) = mean(epI.plan_ms(:));
        end
        hb = bar(1:nEp, [encMean, flwMean, plnMean], 'stacked');
        hb(1).FaceColor = C.blue;
        hb(2).FaceColor = C.green;
        hb(3).FaceColor = C.orange;
        xlabel('Episode Index');
        ylabel('Latency (ms / step)');
        title(sprintf('Online Runtime Breakdown (Mean = %.1f ms)', double(data.summary.Latency_ms)));
        legend({'JEPA Encode', 'Coupled Flow', 'Topo Plan + MPC'}, 'Location', 'northeast');
    end
    export_fig(f4, fullfile(figDir, 'fig4_calibration_latency'));

    fprintf('[MATLAB Viz] Saved 4 figures to %s\n', figDir);
end

%% Helper Functions
function ep = extract_episode(episodesField, idx)
    if iscell(episodesField)
        ep = episodesField{min(idx, numel(episodesField))};
    else
        ep = episodesField(min(idx, numel(episodesField)));
    end
end

function draw_box_3d(boxRow, colorRGB, alphaVal)
    cx = boxRow(1); cy = boxRow(2); cz = boxRow(3);
    hx = boxRow(4); hy = boxRow(5); hz = boxRow(6);
    verts = [
        cx-hx, cy-hy, cz-hz;
        cx+hx, cy-hy, cz-hz;
        cx+hx, cy+hy, cz-hz;
        cx-hx, cy+hy, cz-hz;
        cx-hx, cy-hy, cz+hz;
        cx+hx, cy-hy, cz+hz;
        cx+hx, cy+hy, cz+hz;
        cx-hx, cy+hy, cz+hz];
    faces = [1 2 3 4; 5 6 7 8; 1 2 6 5; 2 3 7 6; 3 4 8 7; 4 1 5 8];
    patch('Vertices', verts, 'Faces', faces, 'FaceColor', colorRGB, ...
        'FaceAlpha', alphaVal, 'EdgeColor', [0.3, 0.3, 0.35], 'HandleVisibility', 'off');
end

function draw_cylinder_3d(cylRow, colorRGB, alphaVal)
    cx = cylRow(1); cy = cylRow(2); cz = cylRow(3);
    r = cylRow(4); hh = cylRow(5);
    [X, Y, Z] = cylinder(r, 20);
    X = X + cx; Y = Y + cy;
    Z = (Z - 0.5) * (2 * hh) + cz;
    surf(X, Y, Z, 'FaceColor', colorRGB, 'FaceAlpha', alphaVal, ...
        'EdgeColor', 'none', 'HandleVisibility', 'off');
end

function export_fig(figHandle, basePath)
    exportgraphics(figHandle, [basePath '.pdf'], 'ContentType', 'vector');
    exportgraphics(figHandle, [basePath '.png'], 'Resolution', 300);
end
