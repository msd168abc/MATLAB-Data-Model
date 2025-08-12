tic;
%% 数据预处理
clc;clear;close all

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
grey_gamma_threshold = 0.65; % 关联度阈值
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

% 划分训练集/测试集
features = data1(:, 1: end-5); % 筛选后的原棉质量指标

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
% bestq_in_test = median(in_test); % 最优原棉质量指标（中位数）
maxq_in_test = max(in_test); % 原棉质量指标最大值
minq_in_test = min(in_test); % 原棉质量指标最小值

a1 = 0.7; % 原棉成本权重
a2 = 0.3; % 混合棉质量指标权重
a3 = 0.1; % 成纱质量指标权重

%% GA参数初始化
iter_num = 200; % 迭代次数
group_num = 50; % 种群规模
cross_rate = 0.5;
mutation_rate = 0.3;

num_all = size(in_test, 1); % 辨识参数个数

% 染色体长度
lenchrom = ones(1, num_all);

% 参数上下限约束
limit = [0.01 * ones(num_all, 1) 0.3 * ones(num_all, 1)];

% 配棉用量
total_constraint = 0.7 * sum(stocks_restriction);

% 初始化种群
for i = 1:group_num
    initial = rand(1, length(lenchrom));  % 产生0-1的随机数
    initial_chrom(i,:) = limit(:,1)' + (limit(:,2) - limit(:,1))'.* initial; % 变成一行染色体的形式
    
    % 总重量约束
    scaling_factor = total_constraint / sum(initial_chrom(i,:)); % 缩放因子
    initial_chrom(i,:) = initial_chrom(i,:) * scaling_factor; % 重新分配粒子的值
    
    % 混合棉平均质量指标
    u(i,:) = initial_chrom(i,:) / sum(initial_chrom(i,:)); % 混合棉重量占比
    q_mean = u(i,:) * in_test;
    
    % 混合棉平均质量指标约束
    for l = 1:size(q_mean,2)
        q_mean(:,l) = max(min(q_mean(:,l), maxq_in_test(:,l)), minq_in_test(:,l));
    end
    
    % 计算总成本
    costs = initial_chrom(i,:) * prices_test * 1000;
    all_costs(i) = sum(costs');
    min_cost = min(all_costs);
    max_cost = max(all_costs);
    normalized_costs = (all_costs - min_cost) / (max_cost - min_cost); % 归一化总成本
    
    % 计算混合棉质量指标误差
    mean_error(i) = abs(q_mean - bestq_in_test) * mm';
    min_mean_error = min(mean_error);
    max_mean_error = max(mean_error);
    normalized_mean_error = (mean_error - min_mean_error) / ...
        (max_mean_error - min_mean_error); % 归一化混合棉质量指标误差
    
    % 初始适应度
    error_sum = a1 * normalized_costs + a2 * normalized_mean_error;
    fitness = 1 ./ error_sum;
    %fitness = a1 * normalized_costs + a2 * normalized_mean_error;
end

% 初始全局和局部最优解
[global_fitness, bestindex] = max(fitness); % 全局最优适应度
best_chrom = initial_chrom(bestindex, :);  % 最好的染色体

local_fitness = fitness; % 个体最优适应度
local_chrom = initial_chrom; % 个体最优解

% 每一代种群的平均适应度
avgfitness_gen = zeros(1, iter_num);                            

%% 迭代寻优
input_chrom = initial_chrom;
for i = 1:iter_num
    % 选择
    [new_chrom, new_fitness] = Select(input_chrom, fitness, group_num);
    
    % 交叉
    new_chrom = Cross(cross_rate, lenchrom, new_chrom, group_num, limit);
    
    % 变异
    new_chrom = Mutation(mutation_rate, lenchrom, new_chrom, group_num, i, iter_num, limit);
    
    % 更新适应度
    for j = 1:group_num
        
        % 个体位置限制
        new_chrom(j,:) = max(min(new_chrom(j,:), limit(:,2)), limit(:,1));
        
        % 总重量约束
        scaling_factor = total_constraint / sum(new_chrom(j,:)); % 缩放因子
        new_chrom(j,:) = new_chrom(j,:) * scaling_factor; % 重新分配粒子的值
        
        % 混合棉平均质量指标
        u(j,:) = new_chrom(j,:) / sum(new_chrom(j,:)); % 混合棉重量占比
        q_mean = u(j,:) * in_test;
        
        % 混合棉平均质量指标约束
        for l = 1:size(q_mean,2)
            q_mean(:,l) = max(min(q_mean(:,l), maxq_in_test(:,l)), minq_in_test(:,l));
        end
    
        % 计算总成本
        costs = new_chrom(j,:) * prices_test * 1000;
        all_costs(j) = sum(costs');
        min_cost = min(all_costs);
        max_cost = max(all_costs);
        normalized_costs = (all_costs - min_cost) / (max_cost - min_cost); % 归一化总成本
    
        % 计算混合棉质量指标误差
        mean_error(j) = abs(q_mean - bestq_in_test) * mm';
        min_mean_error = min(mean_error);
        max_mean_error = max(mean_error);
        normalized_mean_error = (mean_error - min_mean_error) / ...
        (max_mean_error - min_mean_error); % 归一化混合棉质量指标误差
    
       % 更新适应度
       error_sum = a1 * normalized_costs + a2 * normalized_mean_error;
       new_fitness = 1 ./ error_sum;

       % 个体最优更新
        if local_fitness(j) < new_fitness(j)
            local_fitness(j) = new_fitness(j);
            local_chrom(j,:) = new_chrom(j,:);
        end
        
        % 群体最优更新
        if global_fitness < new_fitness(j)
            global_fitness = new_fitness(j);
            best_chrom = new_chrom(j,:);
        end

    end

    % 记录每一代的全局最优适应度和平均适应度
    bestfitness_gen(i) = global_fitness;
    avgfitness_gen(i) = sum(new_fitness) / group_num;

end

%% 结果可视化
% 返回最优参数
best_params_GA = best_chrom;
disp('GA最优配棉比重为：')
BestCottonBlendingRatio = best_params_GA

u_best = best_params_GA / sum(best_params_GA);
q_best = u_best.* in_test';
q_mean_best = sum(q_best');
disp('GA最优混合棉平均质量指标为：')
BestMixedCottonQualityIndicator = q_mean_best

% 适应度曲线
figure;
plot(1:length(avgfitness_gen), avgfitness_gen,'k-','LineWidth',1.2);
legend('GA算法平均适应度');
xlabel('迭代次数');
ylabel('适应度值');
box on; % 显示所有边框
set(gca, 'box', 'off'); % 关闭图形区域边框
grid off; % 去掉背景网格线
axis normal;

toc;
disp(['运行时间: ',num2str(toc)]);