% ----------------------------------------------------------------------- %
% Example of use of the funcion NSGAII.m, which performs a Non Sorting Gene-
% tic Algorithm II (NSGA-II), based on Deb2002.                           %
% ----------------------------------------------------------------------- %
%   Author:  Victor Martinez Cagigal                                      %
%   Date:    22/12/2017                                                   %
%   E-mail:  vicmarcag (at) gmail (dot) com                               %
% ----------------------------------------------------------------------- %
%   References:                                                           %
%    [1] Deb, K., Pratap, A., Agarwal, S., & Meyarivan, T. A. M. T. (2002)%
%        A fast and elitist multiobjective genetic algorithm: NSGA-II.    %
%        IEEE transactions on evolutionary computation, 6(2), 182-197.    %
% ----------------------------------------------------------------------- %

%% 数据预处理 
clc; clear; close all;

% 设置随机数种子
rng(19);

% 导入数据
orig_data = xlsread('配棉数据.xlsx');

% 标准化
[data, ~] = mapminmax(orig_data');
data = data';

multi_features = data(:, 1: end-5); % 原棉质量指标
multi_labels = data(:, end-4: end-2); % 成纱质量指标

% 初始化灰色关联度
grey_gamma_values = zeros(size(multi_labels, 2), size(multi_features, 2));

% 计算原棉质量指标与成纱质量指标之间的灰色关联度
a = 0.5; % 分辨系数
for i = 1:size(multi_labels, 2)
    % 绝对值矩阵
    abs_data = abs(multi_features - multi_labels(:, i));
    d_max = max(max(abs_data));
    d_min = min(min(abs_data));
    % 关联系数
    laimte = (d_min + a * d_max) ./ (abs_data + a * d_max);
    grey_gamma = mean(laimte);
    grey_gamma_values(i,:) = grey_gamma;
end

% 筛选原棉质量指标序列号
grey_gamma_threshold = 0.66; % 关联度阈值
selected_idx = 1:size(multi_features, 2); % 初始化序列号
for i = 1:size(multi_features, 2) % 列循环
    keep_column = false; % 用于标记是否保留当前列
    for j = 1:size(multi_labels, 2) % 行循环
        if grey_gamma_values(j, i) > grey_gamma_threshold
            % 如果在每一列的灰色关联度中有1个值大于阈值，标记保留当前列
            keep_column = true;
            break; % 跳出行循环
        end
    end
    if ~keep_column
        % 如果不保留当前列，将其从selected_idx中移除
        selected_idx = setdiff(selected_idx, i);
    end
end

% 从grey_gamma_values中提取筛选后的列
grey_gamma_final = grey_gamma_values(:, selected_idx);

% 从orig_data中提取筛选后的列
data1 = orig_data(:, end-4: end); 
data1 = [orig_data(:, selected_idx), data1];

% 筛选后的原棉质量指标
features = data1(:, 1: end-5);

prices = data1(:, end-1); % 原棉批号单价
stocks = data1(:, end); % 原棉批号库存
labels = data1(:, end-4: end-2); % 成纱质量指标

% 原棉质量指标权重
m = sum(grey_gamma_final); % 每一列求和 
mm = m / sum(m); % 每一列占所有列的比例

num_samples = size(features, 1);
num_train = round(0.8 * num_samples);

% 随机抽取训练集
idx = randperm(num_samples, num_train);
in_train = features(idx, :);
out_train = labels(idx, :);

% 余下补集作为测试集
idx_test = setdiff(1:num_samples, idx);
in_test = features(idx_test, :);
out_test = labels(idx_test, :);

prices_test = prices(idx_test); % 测试的原棉批次单价
stocks_test = stocks(idx_test); % 测试的原棉批次总库存
stocks_restriction = stocks_test * 0.02; % 测试的原棉批次总库存约束

bestq_in_test = mean(in_test); % 最优原棉质量指标（平均值）
maxq_in_test = [inf inf 4.77 76.25 0.97 79.69 0.92 2.10 19.28 9.46 3.18 0.78]; % 混合棉质量指标最大值
minq_in_test = [83.39 29.42 3.85 0 0 70.80 0.85 0 0 7.49 2.06 0.04]; % 混合棉质量指标最小值

% 决策变量维度
dimen = size(in_test, 1);

% 决策变量上下限
for i = 1:dimen
    max_stocks(i) = stocks_restriction(i) - 0.01;
    min_stocks(i) = 0.01;
end

% 配棉用量
total_weight = 0.7 * sum(stocks_restriction);

% 保存相关参数
save('prices_test.mat','prices_test')
save('in_test.mat','in_test')
save('bestq_in_test.mat','bestq_in_test')
save('mm.mat','mm')

%% NSGA-II参数设置
% 选择要优化的多目标函数
MultiObjFnc = 'peimian';

% 检查MultiObjFnc的值
switch MultiObjFnc
    case 'peimian'
        MultiObj.fun = @(x) [total_cost(x), quality_error(x)];
        MultiObj.nVar = dimen;
        MultiObj.var_min = min_stocks;
        MultiObj.var_max = max_stocks;
        MultiObj.var_sum = total_weight;
        MultiObj.pei_test = in_test;
        MultiObj.maxQ_pei_test = maxq_in_test;
        MultiObj.minQ_pei_test = minq_in_test;
end

% 参数设置
params.Np = 100;        % 种群中染色体数量
params.maxgen = 299;    % 最大迭代次数
params.pc = 0.9;        % 交叉概率
params.pm = 0.6;        % 变异概率
params.ms = 0.1;        % 变异强度

% 调用NSGA-II函数
[final_pareto_front, final_pareto_variables] = NSGAII(params, MultiObj);

% 配棉方案
best_params1 = final_pareto_variables(1,:);
best_params2 = final_pareto_variables(8,:);
best_params3 = final_pareto_variables(15,:);
best_params4 = final_pareto_variables(22,:);
best_params5 = final_pareto_variables(29,:);
best_params6 = final_pareto_variables(36,:);

% 混合棉质量指标
u_best1 = best_params1 / sum(best_params1);
q_mean_best1 = u_best1 * in_test;
u_best2 = best_params2 / sum(best_params2);
q_mean_best2 = u_best2 * in_test;
u_best3 = best_params3 / sum(best_params3);
q_mean_best3 = u_best3 * in_test;
u_best4 = best_params4 / sum(best_params4);
q_mean_best4 = u_best4 * in_test;
u_best5 = best_params5 / sum(best_params5);
q_mean_best5 = u_best5 * in_test;
u_best6 = best_params6 / sum(best_params6);
q_mean_best6 = u_best6 * in_test;

%% NSGA-II寻优
function [pareto_front, pareto_variables] = NSGAII(params, MultiObj)
    % 参数设置
    Np      = params.Np;        % 种群中染色体数量
    maxgen  = params.maxgen;    % 最大迭代次数
    pc      = params.pc;        % 交叉概率
    pm      = params.pm;        % 变异概率
    ms      = params.ms;        % 变异强度
    fun     = MultiObj.fun;     % 目标函数
    nVar    = MultiObj.nVar;    % 变量的数量（维度或目标的数量）
    var_min = MultiObj.var_min(:);  % 每个变量的最小值
    var_max = MultiObj.var_max(:);  % 每个变量的最大值
    var_sum = MultiObj.var_sum; % 所有变量的和
    pei_test = MultiObj.pei_test; % 用于配棉的原棉
    maxQ_pei_test = MultiObj.maxQ_pei_test; % 混合棉质量指标最大值
    minQ_pei_test = MultiObj.minQ_pei_test; % 混合棉质量指标最小值

    % 初始化
    gen = 1;
    
    % 生成初始父代P
    P = repmat((var_max - var_min)', Np, 1) .* rand(Np, nVar) + repmat(var_min', Np, 1);
    
    for i = 1:Np
        % 总重量约束
        scaling_factor = var_sum / sum(P(i, :)); % 缩放因子
        P(i, :) = P(i, :) * scaling_factor; % 重新分配染色体的值

        % 染色体范围限制(库存约束)
        P(i, :) = max(min(P(i, :), var_max'), var_min');
        
        U(i,:) = P(i, :)/ sum(P(i, :)); % 混合棉重量占比
        Q_mean(i,:) = U(i,:) * pei_test; % 混合棉平均质量指标

        % 混合棉平均质量指标约束
        for k = 1:size(Q_mean,2)
            Q_mean(:,k) = max(min(Q_mean(:,k), maxQ_pei_test(:,k)), minQ_pei_test(:,k));
        end
    end
    
    % 计算初始种群适应度
    Pfit  = fun(P);    
    % 快速非支配排序，得到初始染色体的等级Prank
    Prank = FastNonDominatedSorting_Vectorized(Pfit);
    % 根据等级选择一个父代
    [P,~] = selectParentByRank(P, Prank);
    % 应用交叉和变异产生初始子代Q
    Q = applyCrossoverAndMutation(P, pc, pm, ms, var_max, var_min);
    
    for i = 1:Np
        % 总重量约束
        scaling_factor = var_sum / sum(Q(i, :)); % 缩放因子
        Q(i, :) = Q(i, :) * scaling_factor; % 重新分配染色体的值

        % 染色体范围限制(库存约束)
        Q(i, :) = max(min(Q(i, :), var_max'), var_min');
        
        U(i,:) = Q(i, :)/ sum(Q(i, :)); % 混合棉重量占比
        Q_mean(i,:) = U(i,:) * pei_test; % 混合棉平均质量指标

        % 混合棉平均质量指标约束
        for k = 1:size(Q_mean,2)
            Q_mean(:,k) = max(min(Q_mean(:,k), maxQ_pei_test(:,k)), minQ_pei_test(:,k));
        end
    end

    % 绘制初始帕累托前沿和分布情况
    if(size(Pfit, 2) == 2) % 两目标优化
        h_fig = figure(1);
        h_par = scatter(Pfit(Prank == 1, 1), Pfit(Prank == 1, 2), 40, 'filled', 'markerFaceAlpha', 0.3, ...
            'MarkerFaceColor', [128 193 219]./255); hold on;
        h_rep = plot(Pfit(Prank == 1, 1), Pfit(Prank == 1, 2), 'ok','LineWidth', 1); hold on;
        grid on;
        xlabel('Total cost of mixed cotton/RMB');
        ylabel('Absolute error of mixed cotton fiber indexes');
        drawnow;
        set(gca, 'box', 'off');
        grid off;
        axis square;
    end
    display(['第' num2str(gen) '代 - Pareto前沿大小: ' num2str(sum(Prank == 1))]);

    % NSGA-II主循环
    stopCondition = false;
    while ~stopCondition

        % 合并父代和子代，得到新种群R
        R = [P; Q];

        % 计算新种群适应度
        Rfit = real(fun(R));
        % 快速非支配排序，得到新种群的等级Rrank
        Rrank = FastNonDominatedSorting_Vectorized(Rfit);

        % 绘制当前帕累托前沿和过往分布情况
        if(size(Rfit, 2) == 2)
            figure(h_fig); delete(h_rep);
            h_par = scatter(Rfit(Rrank == 1, 1), Rfit(Rrank == 1, 2), 40, 'filled', 'markerFaceAlpha', 0.3, ...
                'MarkerFaceColor', [128 193 219]./255); hold on;
            h_rep = plot(Rfit(Rrank == 1, 1), Rfit(Rrank == 1, 2), 'ok','LineWidth', 1);hold on;
            grid on;
            xlabel('Total cost of mixed cotton/RMB');
            ylabel('Absolute error of mixed cotton fiber indexes');
            drawnow;
            set(gca, 'box', 'off');
            grid off;
            axis square;
        end
        display(['第' num2str(gen) '代 - Pareto前沿大小: ' num2str(sum(Rrank == 1))]);

        % 对新种群按照等级排序
        [Rrank, idx] = sort(Rrank, 'ascend');
        Rfit = Rfit(idx, :);
        R = R(idx, :);

        % 计算新种群的拥挤度距离和等级
        [Rcrowd, Rrank, ~, R] = crowdingDistances(Rrank, Rfit, R);

        % 根据拥挤距离和等级，选择新的父代P
        P = selectParentByRankAndDistance(Rcrowd, Rrank, R);

        % 应用交叉和变异产生新的子代Q
        Q = applyCrossoverAndMutation(P, pc, pm, ms, var_max, var_min);

        for i = 1:Np
            % 总重量约束
            scaling_factor = var_sum / sum(Q(i, :)); % 缩放因子
            Q(i, :) = Q(i, :) * scaling_factor; % 重新分配染色体的值

            % 染色体范围限制(库存约束)
            Q(i, :) = max(min(Q(i, :), var_max'), var_min');

            U(i,:) = Q(i, :)/ sum(Q(i, :)); % 混合棉重量占比
            Q_mean(i,:) = U(i,:) * pei_test; % 混合棉平均质量指标
            
            % 混合棉平均质量指标约束
            for k = 1:size(Q_mean,2)
                Q_mean(:,k) = max(min(Q_mean(:,k), maxQ_pei_test(:,k)), minQ_pei_test(:,k));
            end
        end
        
        % 获取最终的帕累托前沿和对应的决策变量
        pareto_front = Rfit(Rrank == 1, :);
        pareto_variables = R(Rrank == 1, :);

        % 更新迭代次数
        gen = gen + 1;

        % 更新停止条件
        if gen > maxgen
            stopCondition = true; 
        end
    end
end

%% 辅助函数
% 目标函数一(混合棉总成本)
function all_costs = total_cost(x)
    % 加载数据
    load('prices_test.mat');
    % 计算总成本
    all_costs = x * prices_test * 1000;
    
end

% 目标函数二(混合棉综合质量误差)
function mean_error = quality_error(x)
    % 加载数据
    load('in_test.mat');
    load('bestq_in_test.mat');
    load('mm.mat');
    u = x ./ sum(x,2);  % 混合棉重量占比
    q_mean = u * in_test;  % 混合棉平均质量指标
    mean_error = abs(q_mean - bestq_in_test) * mm';  % 计算质量指标误差
    
end

% 二元锦标赛选择策略
function [P1, P1rank] = selectParentByRank(P, Prank)
    % 随机选择两个个体
    N = length(Prank);    
    left_idx  = randi(N, N, 1);
    right_idx = randi(N, N, 1);
    while sum(left_idx == right_idx) > 0
        right_idx(left_idx == right_idx) = randi(N, sum(left_idx == right_idx), 1);
    end

    % 进行锦标赛
    winners = zeros(N, 1);
    winners(Prank(left_idx) <= Prank(right_idx)) = left_idx(Prank(left_idx) <= Prank(right_idx));
    winners(Prank(right_idx) < Prank(left_idx)) = right_idx(Prank(right_idx) < Prank(left_idx));

    % 选择两个种群
    P1 = P(winners, :);
    P1rank = Prank(winners, :);
end

% 拥挤距离计算策略
function [sortCrowd, sortRank, sortFit, sortPop] = crowdingDistances(rank, fitness, pop)
    % 初始化
    sortPop = [];
    sortFit = [];
    sortRank = [];
    sortCrowd = [];

    Npf = length(unique(rank));
    for pf = 1:1:Npf
        index = find(rank == pf);
        temp_fit = fitness(index, :);
        temp_rank = rank(index, :);
        temp_pop = pop(index, :);

        % 按第一个维度排序
        [temp_fit, sort_idx] = sortrows(temp_fit, 1);
        temp_rank = temp_rank(sort_idx);
        sortFit = [sortFit; temp_fit];
        sortRank = [sortRank; temp_rank];
        sortPop = [sortPop; temp_pop(sort_idx, :)];

        % 拥挤距离
        temp_crowd = zeros(size(temp_rank));
        for m = 1:1:size(fitness, 2)
            temp_max = max(temp_fit(:, m));
            temp_min = min(temp_fit(:, m));
            for l = 2:1:length(temp_crowd)-1
                temp_crowd(l) = temp_crowd(l) + (abs(temp_fit(l-1, m)-temp_fit(l+1, m)))./(temp_max-temp_min);
            end
        end
        temp_crowd(1) = Inf;
        temp_crowd(length(temp_crowd)) = Inf;
        sortCrowd = [sortCrowd; temp_crowd];
    end
end

% 精英选择策略
function [newParent] = selectParentByRankAndDistance(Rcrowd, Rrank, R)
    % 初始化
    N = length(Rcrowd) / 2;
    Npf = length(unique(Rrank));
    newParent = zeros(N, size(R, 2));

    % 选择染色体
    pf = 1;
    numberOfSolutions = 0;
    while pf <= Npf
        % 如果当前等级的个体数量不超过需要选择的总数N
        if numberOfSolutions + sum(Rrank == pf) <= N
            % 直接将当前等级的个体添加到新父代中
            newParent(numberOfSolutions+1:numberOfSolutions+sum(Rrank == pf),:) = R(Rrank == pf,:);
            numberOfSolutions = numberOfSolutions + sum(Rrank == pf);

        else
            % 如果当前等级的个体数量超过了需要选择的总数N
            rest = N - numberOfSolutions; % 计算剩余需要选择的个体数量rest
            lastPF = R(Rrank == pf,:);
            lastPFdist = Rcrowd(Rrank == pf);
            [~, idx] = sort(lastPFdist, 'descend');
            lastPF = lastPF(idx,:);
            % 将当前等级的前rest个个体添加到新父代中
            newParent(numberOfSolutions+1:numberOfSolutions+rest,:) = lastPF(1:rest,:);
            numberOfSolutions = numberOfSolutions + rest;
        end
        pf = pf + 1;
    end
end

% 交叉和变异策略
function Q = applyCrossoverAndMutation(parent, pc, pm, ms, var_max, var_min)
    % 参数
    N = size(parent, 1);
    nVar = size(parent, 2);

    % 初始化子代
    Q = parent;

    % 交叉
    cross_idx = rand(N, 1) < pc;
    cross_idx = find(cross_idx);
    for c = 1:1:length(cross_idx)
        selected = randi(N, 1, 1);
        while selected == c
            selected = randi(N, 1, 1);
        end
        cut = randi(nVar, 1, 1);
        Q(c, :) = [parent(c, 1:cut), parent(selected, cut+1:nVar)];
    end

    % 变异使用高斯分布
    mutatedPop = Q + ms .* repmat((var_max - var_min)', N, 1) .* randn(N, nVar);
    minVal = repmat(var_min', N, 1);
    maxVal = repmat(var_max', N, 1);
    mutatedPop(mutatedPop < minVal) = minVal(mutatedPop < minVal);
    mutatedPop(mutatedPop > maxVal) = maxVal(mutatedPop > maxVal);

    % 以概率pm变异子代
    mut_idx = rand(N, nVar) < pm;
    Q(mut_idx) = mutatedPop(mut_idx);
end

% 非向量化的快速非支配排序策略
function [RANK] = FastNonDominatedSorting_Loop(fitness)
    % 初始化
    Np = size(fitness, 1);
    N = zeros(Np, 1);
    S{Np, 1} = [];
    PF{Np, 1} = [];
    RANK = NaN(Np, 1);

    % 主算法
    for p_idx = 1:1:Np
        p = fitness(p_idx, :);
        for q_idx = 1:1:Np
            q = fitness(q_idx, :);
            if dominates(p, q)
                S{p_idx, 1} = [S{p_idx, 1}; q_idx];
            elseif dominates(q, p)
                N(p_idx) = N(p_idx) + 1;
            end
        end
        if N(p_idx) == 0
            RANK(p_idx) = 1;
            PF{1, 1} = [PF{1, 1}; p_idx];
        end
    end
    i = 1;
    while ~isempty(PF{i, 1})
        Q = [];
        currPF = PF{i, 1};
        for p_idx = 1:1:length(currPF)
            Sp = S{currPF(p_idx), 1};
            for q_idx = 1:1:length(Sp)
                N(Sp(q_idx)) = N(Sp(q_idx)) - 1;
                if(N(Sp(q_idx)) == 0)
                    RANK(Sp(q_idx)) = i + 1;
                    Q = [Q; Sp(q_idx)];
                end
            end
        end
        i = i + 1;
        PF{i, 1} = Q;
    end
end

% 向量化的快速非支配排序策略，提高计算效率
function [RANK] = FastNonDominatedSorting_Vectorized(fitness)
    % 初始化
    Np = size(fitness, 1);
    RANK = zeros(Np, 1);
    current_vector = (1:1:Np)';
    current_pf = 1;
    all_perm = [repmat((1:1:Np)', Np', 1), reshape(repmat((1:1:Np), Np, 1), Np^2, 1)];
    all_perm(all_perm(:, 1) == all_perm(:, 2), :) = [];

    % 计算每个帕累托前沿
    while ~isempty(current_vector)

        % 检查是否只有一个粒子
        if length(current_vector) == 1
            RANK(current_vector) = current_pf;
            break;
        end

        % 非支配粒子
            % 注意：nchoosek 的计算时间呈指数增长，因此最好采用包含重复的所有组合，
            % 使用循环（准线性增长）或 repmats（线性增长）
            % all_perm = nchoosek(current_vector, 2);   
            % all_perm = [all_perm; [all_perm(:, 2) all_perm(:, 1)]];     
        d = dominates(fitness(all_perm(:, 1), :), fitness(all_perm(:, 2), :));
        dominated_particles = unique(all_perm(d == 1, 2));

        % 检查是否没有足够的空间容纳更多的帕累托前沿
        if sum(~ismember(current_vector, dominated_particles)) == 0
            break;
        end

        % 更新排名和 current_vector
        non_dom_idx = ~ismember(current_vector, dominated_particles);
        RANK(current_vector(non_dom_idx)) = current_pf;
        all_perm(ismember(all_perm(:, 1), current_vector(non_dom_idx)), :) = [];
        all_perm(ismember(all_perm(:, 2), current_vector(non_dom_idx)), :) = [];
        current_vector(non_dom_idx) = [];
        current_pf = current_pf + 1;
    end
end

% 函数 dominates 返回 true 如果 x 支配 y，否则返回 false
function d = dominates(x, y)
    d = (all(x <= y, 2) & any(x < y, 2));
end
