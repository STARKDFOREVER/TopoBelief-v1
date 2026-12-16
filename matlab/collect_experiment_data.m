% =========================================================================
% TopoBelief MATLAB Experiment Data Collector (EN / 中文)
% EN: Invokes Python closed-loop benchmarks and imports structured .mat
%     experiment bundles (TSR, VR, CR, latency, traces) into MATLAB.
% 中文：调用 Python 闭环评测脚本并导入结构化 .mat 实验数据包，供后续统计分析。
% =========================================================================
%% collect_experiment_data.m
% TopoBelief / Topo-UNIQUE v2 - MATLAB Experimental Data Collector & Aggregator
%
% Supports three workflows:
%   Mode 1 ('run_python'): Launch scripts/eval_closed_loop.py on AirSim,
%       Webots DAT, or Synthetic directly from MATLAB and load the exported .mat.
%   Mode 2 ('aggregate'): Scan outputs/*.mat (and *.json) across multiple
%       methods/seeds, compute summary statistics, and save a unified MATLAB
%       table + .mat bundle + CSV for visualization & paper tables.
%   Mode 3 ('webots_tcp_probe'): Connect directly to the Webots DAT Supervisor
%       over TCP (tcpclient) to log live raw 6-DoF + RGB-D frames inside MATLAB.
%
% Usage in MATLAB:
%   >> cd('/path/to/TopoBelief_v2/matlab')
%   >> results = collect_experiment_data('aggregate');
%   >> results = collect_experiment_data('run_python', 'webots_dat', 'model/planner=topo_unique');
%   >> results = collect_experiment_data('run_python', 'airsim', 'model/planner=topo_unique');

function agg = collect_experiment_data(mode, envType, extraHydraArgs)
    if nargin < 1 || isempty(mode)
        mode = 'aggregate';
    end
    if nargin < 2 || isempty(envType)
        envType = 'synthetic';
    end
    if nargin < 3
        extraHydraArgs = 'model/planner=topo_unique';
    end

    thisDir = fileparts(mfilename('fullpath'));
    repoRoot = fileparts(thisDir);
    outDir = fullfile(repoRoot, 'outputs');
    resDir = fullfile(thisDir, 'results');
    if ~exist(resDir, 'dir')
        mkdir(resDir);
    end

    switch lower(mode)
        case 'run_python'
            matOut = fullfile(outDir, sprintf('eval_%s.mat', envType));
            jsonOut = fullfile(outDir, sprintf('eval_%s.json', envType));
            if strcmpi(envType, 'airsim')
                evalPreset = 'eval=airsim_bifurcation';
            elseif strcmpi(envType, 'webots_dat')
                evalPreset = 'eval=dat_bench';
            else
                evalPreset = sprintf('eval.env_type=%s', envType);
            end

            cmd = sprintf( ...
                'cd "%s" && PYTHONPATH=. python3 scripts/eval_closed_loop.py %s eval.save_traces=true eval.output_json="%s" eval.output_mat="%s" %s', ...
                repoRoot, evalPreset, jsonOut, matOut, extraHydraArgs);
            fprintf('[MATLAB Collector] Running:\n  %s\n', cmd);
            [status, cmdout] = system(cmd);
            fprintf('%s\n', cmdout);
            if status ~= 0
                error('TopoBelief Python evaluation failed (exit code %d).', status);
            end
            fprintf('[MATLAB Collector] Loaded newly exported dataset: %s\n', matOut);
            agg = load(matOut);
            save(fullfile(resDir, sprintf('latest_%s.mat', envType)), '-struct', 'agg');

        case 'webots_tcp_probe'
            fprintf('[MATLAB Collector] Connecting to Webots DAT Supervisor on 127.0.0.1:5556...\n');
            agg = collect_live_webots_tcp('127.0.0.1', 5556, 30, 0.08);
            save(fullfile(resDir, 'webots_tcp_live_log.mat'), '-struct', 'agg');
            fprintf('[MATLAB Collector] Saved live Webots TCP log to matlab/results/webots_tcp_live_log.mat\n');

        case 'aggregate'
            matFiles = dir(fullfile(outDir, '*.mat'));
            if isempty(matFiles)
                warning('No .mat files found in %s. Checking JSON files to convert...', outDir);
                jsonFiles = dir(fullfile(outDir, 'eval_*.json'));
                for k = 1:numel(jsonFiles)
                    if contains(jsonFiles(k).name, '_traces.json')
                        continue;
                    end
                    jPath = fullfile(outDir, jsonFiles(k).name);
                    [~, stem, ~] = fileparts(jsonFiles(k).name);
                    mPath = fullfile(outDir, [stem '.mat']);
                    convCmd = sprintf( ...
                        'cd "%s" && PYTHONPATH=. python3 scripts/export_matlab_dataset.py --summary-json "%s" --output-mat "%s" --method-name "%s"', ...
                        repoRoot, jPath, mPath, stem);
                    system(convCmd);
                end
                matFiles = dir(fullfile(outDir, '*.mat'));
            end

            if isempty(matFiles)
                error('No experiment .mat or eval_*.json files found in %s.', outDir);
            end

            nRuns = numel(matFiles);
            Method = strings(nRuns, 1);
            EnvType = strings(nRuns, 1);
            TSR = zeros(nRuns, 1);
            VR = zeros(nRuns, 1);
            ART = zeros(nRuns, 1);
            CR = zeros(nRuns, 1);
            MAE = zeros(nRuns, 1);
            ECE = zeros(nRuns, 1);
            Latency_ms = zeros(nRuns, 1);
            DAT_Reward = zeros(nRuns, 1);
            runs = cell(nRuns, 1);

            for i = 1:nRuns
                fpath = fullfile(outDir, matFiles(i).name);
                data = load(fpath);
                runs{i} = data;
                s = data.summary;
                Method(i) = string(s.method_name);
                EnvType(i) = string(s.env_type);
                TSR(i) = double(s.TSR);
                VR(i) = double(s.VR);
                ART(i) = double(s.ART);
                CR(i) = double(s.CR);
                MAE(i) = double(s.MAE);
                ECE(i) = double(s.ECE);
                Latency_ms(i) = double(s.Latency_ms);
                if isfield(s, 'Mean_DAT_Reward')
                    DAT_Reward(i) = double(s.Mean_DAT_Reward);
                end
            end

            summaryTable = table(Method, EnvType, TSR, VR, ART, CR, MAE, ECE, Latency_ms, DAT_Reward);
            disp(summaryTable);

            csvPath = fullfile(resDir, 'benchmark_summary.csv');
            writetable(summaryTable, csvPath);

            agg = struct();
            agg.summaryTable = summaryTable;
            agg.runs = runs;
            agg.fileNames = string({matFiles.name}');
            save(fullfile(resDir, 'topobelief_benchmark_data.mat'), '-struct', 'agg');
            fprintf('[MATLAB Collector] Aggregated %d runs -> %s\n', nRuns, csvPath);

        otherwise
            error('Unsupported mode "%s". Use "run_python", "aggregate", or "webots_tcp_probe".', mode);
    end
end

%% Direct MATLAB TCP Client for Webots DAT Supervisor (optional raw logger)
function logData = collect_live_webots_tcp(host, port, numSteps, dt)
    client = tcpclient(host, port, 'Timeout', 15);
    cleanupObj = onCleanup(@() clear('client'));

    % Send reset packet
    resetReq = struct( ...
        'cmd', 'reset', ...
        'seed', 42, ...
        'scenario_type', 'corner_l_occlusion', ...
        'dt', dt, ...
        'boxes', [5.5, 0.8, 2.0, 0.8, 1.6, 2.0], ...
        'cylinders', zeros(0, 5), ...
        'observer_init', [0.0, 0.0, 2.0], ...
        'target_init', [3.5, 0.0, 0.85], ...
        'num_distractors', 2);
    send_json_packet(client, resetReq);
    [hdr, ~, ~] = recv_frame_packet(client);

    obsPos = zeros(numSteps, 3);
    tgtPos = zeros(numSteps, 3);
    collided = zeros(numSteps, 1);
    timeVec = (0:numSteps-1)' * dt;

    pObs = double(hdr.obs_pos(:)');
    pTgt = double(hdr.tgt_pos(:)');

    for k = 1:numSteps
        obsPos(k, :) = pObs;
        tgtPos(k, :) = pTgt;
        pTgtNext = pTgt + [1.2 * dt, 0.35 * sin(0.4 * k) * dt, 0.0];
        rel = pTgtNext - pObs;
        yaw = atan2(rel(2), rel(1));
        pObsNext = pObs + 0.35 * [rel(1), rel(2), 0.0] * dt;

        stepReq = struct( ...
            'cmd', 'step', ...
            'target_pos', pTgtNext, ...
            'target_vel', (pTgtNext - pTgt) / dt, ...
            'obs_next_pos', pObsNext, ...
            'obs_yaw', yaw, ...
            'dt', dt);
        send_json_packet(client, stepReq);
        [hdr, ~, ~] = recv_frame_packet(client);
        pObs = double(hdr.obs_pos(:)');
        pTgt = double(hdr.tgt_pos(:)');
        collided(k) = double(hdr.collided);
    end

    send_json_packet(client, struct('cmd', 'close'));
    logData = struct('time_s', timeVec, 'obs_pos', obsPos, 'tgt_pos', tgtPos, 'collided', collided);
end

function send_json_packet(client, payloadStruct)
    raw = uint8(jsonencode(payloadStruct));
    lenBytes = typecast(swapbytes(uint32(numel(raw))), 'uint8');
    write(client, [lenBytes, raw]);
end

function [hdr, rgbImg, depthImg] = recv_frame_packet(client)
    lenBytes = read(client, 4, 'uint8');
    hdrLen = double(swapbytes(typecast(lenBytes, 'uint32')));
    hdrRaw = read(client, hdrLen, 'uint8');
    hdr = jsondecode(char(hdrRaw));

    rgbImg = [];
    depthImg = [];
    if isfield(hdr, 'rgb_bytes') && hdr.rgb_bytes > 0
        rgbRaw = read(client, hdr.rgb_bytes, 'uint8');
        rgbImg = permute(reshape(rgbRaw, [3, hdr.img_width, hdr.img_height]), [3, 2, 1]);
    end
    if isfield(hdr, 'depth_bytes') && hdr.depth_bytes > 0
        depthRaw = read(client, hdr.depth_bytes, 'uint8');
        depthImg = reshape(typecast(depthRaw, 'single'), [hdr.img_width, hdr.img_height])';
    end
end
