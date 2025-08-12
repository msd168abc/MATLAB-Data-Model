%% 数据预处理
clc;clear;close all

% 设置随机数种子
rng(8);
% rng(50),rng(75);条干CV.xlsx;关联度阈值0.65;训练集/测试集划分比例0.8

% 导入数据
orig_data = xlsread('条干CV2.xlsx');

% 标准化
[data, ~] = mapminmax(orig_data');
data = data';

% 绝对值矩阵最大值/最小值
abs_data = abs(data(:, 1:end-1)-data(:, end));
d_max = max(max(abs_data));
d_min = min(min(abs_data));

a = 0.5; % 分辨系数 

% 计算原棉指标关联系数/关联度
laimte = (d_min + a * d_max)./(abs_data + a * d_max);
grey_gamma = mean(laimte);

% 筛选原棉指标序列号
grey_gamma_threshold = 0.65;
[~, idx] = sort(grey_gamma,'descend');
selected_idx = idx(grey_gamma(idx) > grey_gamma_threshold);

% 从orig_data中提取筛选后的列
data1 = orig_data(:, end); 
data1 = [orig_data(:, selected_idx), data1];

% 划分训练集/测试集
features = data1(:, 1:end-1);   
labels = data1(:, end); % 最后一列为标签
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

% 数据标准化
[input_train, ps1] = mapminmax(in_train');
input_train = input_train';
input_test = mapminmax('apply',in_test', ps1);
input_test = input_test';

[output_train, ps2] = mapminmax(out_train');
output_train = output_train';
output_test = mapminmax('apply', out_test', ps2);
output_test = output_test';

%% PSO参数初始化
maxgen = 200; % 迭代次数
sizepop = 30; % 种群规模

% 学习因子
c1 = 2;
c2 = 2;

% 学习因子上下限
c1_max = 2.4;
c1_min = 1.4;
c2_max = 1.6;
c2_min = 0.9;

% 速度上下限
Vmax = 1;
Vmin = -1;

% 位置上下限（超参数c、g、w范围）
popmax = [5,5,1];
popmin = [-5,-5,0];

% 粒子维度
popdimen = size(popmax,2);

% 多项式核阶数
order = 2;

% SVR
num = 10;

% 惯性权重 
wmax = 0.9;
wmin = 0.4;

% 初始化粒子
for i = 1:sizepop
    % 初始化位置
    for j = 1:popdimen
        pop(i,j) = (popmax(j) - popmin(j)) * rand + popmin(j);
    end
    % 初始化速度
    V(i,:) = Vmax * rands(1,popdimen);
    % 初始适应度
    fitness(i) = fitenss_function(input_train, output_train, pop(i,1), pop(i,2), pop(i,3), order, num);
end

% 初始全局和局部最优解
[global_fitness, bestindex] = min(fitness); % 全局最优适应度
global_x = pop(bestindex,:); % 全局最优解

local_fitness = fitness; % 个体最优适应度
local_x = pop; % 个体最优解

% 每一代种群的平均适应度
avgfitness_gen = zeros(1, maxgen);

%% 迭代寻优
for i = 1:maxgen
    for j = 1:sizepop
        % 动态线性调整学习因子
        c1 = c1_max - c1_min * i / maxgen;
        c2 = c2_min + c2_max * i / maxgen;
        
        % 线性递减惯性权重
        w = wmax - (wmax - wmin) * i / maxgen;
        
        % 速度更新
        V(j,:) = w * V(j,:) + c1 * rand * (local_x(j,:) - pop(j,:)) + c2 * rand * (global_x - pop(j,:));
        
        % 速度限制
        V(j,:) = max(min(V(j,:), Vmax), Vmin);
        
        % 位置更新
        pop(j,:) = pop(j,:) + V(j,:);
        
        % 位置限制
        pop(j,:) = max(min(pop(j,:), popmax), popmin);
        
        % 更新适应度
        fitness(j) = fitenss_function(input_train, output_train, pop(j,1), pop(j,2), pop(j,3), order, num);
        
        % 个体最优更新
        if local_fitness(j) > fitness(j)
            local_fitness(j) = fitness(j);
            local_x(j,:) = pop(j,:);
        end
        
        % 群体最优更新
        if global_fitness > fitness(j)
            global_fitness = fitness(j);
            global_x = pop(j,:);
        end
        
    end
    
    % 记录每一代的全局最优适应度和平均适应度
    bestfitness_gen(i) = global_fitness;
    avgfitness_gen(i) = sum(fitness)/sizepop;
    
end

% 返回最优参数
fitnesszbest_pso = global_fitness;
best_params_pso = global_x;

disp('PSO优化最优参数');
str = sprintf( 'Best C = %.4f Best g = %.4f Best w = %.4f',...
    num^best_params_pso(1), num^best_params_pso(2), best_params_pso(3));
disp(str);

%% PSO-SVR模型预测
polyKernelMatrix_train = (1 + input_train * input_train').^order;
gaussianKernelMatrix_train = exp(-pdist2(input_train, input_train).^2 / (2 * (num^best_params_pso(2))^2));
combinedKernel_train = (1 - best_params_pso(3)) * gaussianKernelMatrix_train + best_params_pso(3) * polyKernelMatrix_train;
svrmodel_combined_train = fitrsvm(combinedKernel_train, output_train, 'BoxConstraint', num^best_params_pso(1));
Predict1_pso = predict(svrmodel_combined_train, combinedKernel_train);
predict1_pso = mapminmax('reverse', Predict1_pso, ps2);

polyKernelMatrix_test = (1 + input_test * input_test').^order;
gaussianKernelMatrix_test = exp(-pdist2(input_test, input_test).^2 / (2 * (num^best_params_pso(2))^2));
combinedKernel_test = (1 - best_params_pso(3)) * gaussianKernelMatrix_test + best_params_pso(3) * polyKernelMatrix_test;
svrmodel_combined_test = fitrsvm(combinedKernel_test, output_test, 'BoxConstraint', num^best_params_pso(1));
Predict2_pso = predict(svrmodel_combined_test, combinedKernel_test);
predict2_pso = mapminmax('reverse', Predict2_pso, ps2);

%% 计算预测误差
mse_pso_train = mean((out_train - predict1_pso).^2);
rmse_pso_train = sqrt(mean((out_train - predict1_pso).^2));
mae_pso_train = mean(abs(out_train - predict1_pso));
mre_pso_train = mean(abs((out_train - predict1_pso)./ out_train));
corr_pso_train = corrcoef(out_train, predict1_pso);
r_pso_train = corr_pso_train(1, 2);

mse_pso_test = mean((out_test - predict2_pso).^2);
rmse_pso_test = sqrt(mean((out_test - predict2_pso).^2));
mae_pso_test = mean(abs(out_test - predict2_pso));
mre_pso_test = mean(abs((out_test - predict2_pso)./ out_test));
corr_pso_test = corrcoef(out_test, predict2_pso);
r_pso_test = corr_pso_test(1, 2);

%% 结果可视化
% 粒子适应度曲线
figure;
plot(1:length(avgfitness_gen), avgfitness_gen,'-.*','LineWidth',1.2);
hold on;
plot(1:length(bestfitness_gen), bestfitness_gen,'-','LineWidth',1.2);
legend('Average Fitness', 'Best Fitness');
xlabel('Iterations');
ylabel('Fitness Values');
box on; % 显示所有边框
set(gca, 'box', 'off'); % 关闭图形区域边框
grid off; % 去掉背景网格线
axis normal;

% 加载相关参数
load('predict1_pso_gaussSVR.mat');
load('predict2_pso_gaussSVR.mat');

% 训练集预测图像
figure;
subplot(2,1,1);
plot(1:length(out_train), out_train, '-.*', 'LineWidth', 1.2); 
hold on;
plot(1:length(out_train), predict1_pso_gaussSVR, '-', 'LineWidth', 1.2);
plot(1:length(out_train), predict1_pso, '-', 'LineWidth', 1.2);
grid on;
legend('Actual Values','PSO-GaussionSVR','PSO-mixedSVR');
xlabel('Sample Numbers');
ylabel('Yarn CV');
box on; % 显示所有边框
set(gca,'box','off'); % 关闭图形区域边框
grid off; % 去掉背景网格线
axis normal;

% 测试集预测结果对比
subplot(2,1,2);
plot(1:length(out_test), out_test,'-.*', 'LineWidth', 1.2);
hold on;
plot(1:length(out_test), predict2_pso_gaussSVR, '-', 'LineWidth', 1.2);
plot(1:length(out_test), predict2_pso,'-', 'LineWidth', 1.2);
grid on;
legend('Actual Values','PSO-GaussionSVR','PSO-mixedSVR');
xlabel('Sample Numbers');
ylabel('Yarn CV');
box on; % 显示所有边框
set(gca,'box','off'); % 关闭图形区域边框
grid off; % 去掉背景网格线
axis normal;

%% 误差数据
% 训练集误差数据
train_errors = [
    mse_pso_train, rmse_pso_train, mae_pso_train, mre_pso_train, r_pso_train;
];

% 测试集误差数据
test_errors = [
    mse_pso_test, rmse_pso_test, mae_pso_test, mre_pso_test, r_pso_test;
];

%% 定义适应度函数（均方根误差）
function error = fitenss_function(input_train, output_train, c, g, ww, d, num)
% 计算多项式核矩阵
polyKernelMatrix = (1 + input_train * input_train').^d;

% 计算高斯核矩阵
gaussianKernelMatrix = exp(-pdist2(input_train, input_train).^2 / (2 * (num^g)^2));

% 线性加权组合核矩阵
combinedKernel = (1 - ww) * gaussianKernelMatrix + ww * polyKernelMatrix;

% 创建SVR模型
svrmodel_combined = fitrsvm(combinedKernel, output_train, 'BoxConstraint', num^c);
Predict = predict(svrmodel_combined, combinedKernel);
error = mean((output_train - Predict).^2);

end
