%% 数据预处理
clc;clear;close all

% 设置随机数种子
rng(83);

% 导入数据
orig_data = xlsread('条干CV.xlsx');

% 标准化
[data, ~] = mapminmax(orig_data', 0,1);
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
[input_train, ps1] = mapminmax(in_train', 0,1);
input_test = mapminmax('apply',in_test', ps1);

[output_train, ps2] = mapminmax(out_train', 0,1);
output_test = mapminmax('apply', out_test', ps2);

%% BP模型训练和预测
% 节点个数
inputnum = size(input_train,1);
hiddennum = 6;
outputnum = size(output_train,1);

% 创建BP神经网络
net = newff(input_train, output_train, hiddennum,{'tansig', 'purelin'},'trainlm');

% 设置训练参数
net.trainParam.epochs = 100; % 训练步数
net.trainParam.lr = 0.1; % 学习率
net.trainParam.goal = 0.001; % 训练目标
net.trainParam.showWindow = false; % 禁用训练过程图

% 网络训练
net = train(net, input_train, output_train);

% 预测
Predict1 = sim(net, input_train);
predict1 = mapminmax('reverse', Predict1', ps2);

Predict2 = sim(net, input_test);
predict2 = mapminmax('reverse', Predict2', ps2);

%% GA参数初始化
iter_num = 200; % 迭代次数
group_num = 30; % 种群规模
cross_rate = 0.5;
mutation_rate = 0.1;

num_all = inputnum * hiddennum + hiddennum + hiddennum * outputnum + outputnum; % 网络总参数

% 染色体长度
lenchrom = ones(1, num_all);

% 参数范围（权重、阈值）
limit = [-1 * ones(num_all, 1) 1 * ones(num_all, 1)];

% 初始化种群
for i = 1:group_num
    initial = rand(1, length(lenchrom));  % 产生0-1的随机数
    initial_chrom(i,:) = limit(:,1)' + (limit(:,2) - limit(:,1))'.* initial; % 变成一行染色体的形式
    fitness(i) = fitness_function(initial_chrom(i,:), inputnum, hiddennum, outputnum,...
        input_train, output_train);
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
        x = new_chrom(j,:); % 个体
        new_fitness(j) = fitness_function(x, inputnum, hiddennum, outputnum, input_train,output_train);
        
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

% 返回最优参数
best_params_GA = best_chrom;

%% GA-BP模型训练/预测
% 提取最优权重和阈值
w1 = best_params_GA(1: inputnum * hiddennum); % 输入层到隐含层权重
B1 = best_params_GA(inputnum * hiddennum + 1 : inputnum * hiddennum + hiddennum); % 隐含层阈值
w2 = best_params_GA(inputnum * hiddennum + hiddennum + 1 : inputnum * hiddennum...
    + hiddennum + hiddennum * outputnum); % 隐含层到输出层的权重
B2 = best_params_GA(inputnum * hiddennum + hiddennum + hiddennum * outputnum + 1 : inputnum * hiddennum...
    + hiddennum + hiddennum * outputnum + outputnum); % 输出层阈值

% 创建BP神经网络
net1 = newff(input_train, output_train, hiddennum, {'tansig','purelin'},'trainlm');

% 网络权值赋值
net1.iw{1,1} = reshape(w1, hiddennum, inputnum); % 保存w1数据（hiddennum * inputnum矩阵）
net1.lw{2,1} = reshape(w2, outputnum, hiddennum); % 保存w2数据
net1.b{1} = reshape(B1, hiddennum, 1); % 保存B1数据
net1.b{2} = reshape(B2, outputnum, 1); % 保存B2数据

% 设置训练参数
net1.trainParam.epochs = 20;
net1.trainParam.lr = 0.1;
net1.trainParam.goal = 0.001;
net1.trainParam.showWindow = false;

% 训练
net1 = train(net1, input_train, output_train);

Predict1_GA = sim(net1, input_train);
predict1_GA = mapminmax('reverse', Predict1_GA', ps2);

Predict2_GA = sim(net1, input_test);
predict2_GA = mapminmax('reverse', Predict2_GA', ps2);

%% 计算预测误差
mse_train = mean((out_train - predict1).^2);
rmse_train = sqrt(mean((out_train - predict1).^2));
mae_train = mean(abs(out_train - predict1));
mre_train = mean(abs((out_train - predict1)./ out_train));
mape_train = mean(abs((out_train - predict1)./ out_train));
corr_train = corrcoef(out_train, predict1);
r_train = corr_train(1, 2);

mse_test = mean((out_test - predict2).^2);
rmse_test = sqrt(mean((out_test - predict2).^2));
mae_test = mean(abs(out_test - predict2));
mre_test = mean(abs((out_test - predict2)./ out_test));
corr_test = corrcoef(out_test, predict2);
r_test = corr_test(1, 2);

mse_GA_train = mean((out_train - predict1_GA).^2);
rmse_GA_train = sqrt(mean((out_train - predict1_GA).^2));
mae_GA_train = mean(abs(out_train - predict1_GA));
mre_GA_train = mean(abs((out_train - predict1_GA)./ out_train));
corr_GA_train = corrcoef(out_train, predict1_GA);
r_GA_train = corr_GA_train(1, 2);

mse_GA_test = mean((out_test - predict2_GA).^2);
rmse_GA_test = sqrt(mean((out_test - predict2_GA).^2));
mae_GA_test = mean(abs(out_test - predict2_GA));
mre_GA_test = mean(abs((out_test - predict2_GA)./ out_test));
corr_GA_test = corrcoef(out_test, predict2_GA);
r_GA_test = corr_GA_test(1, 2);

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

% 训练集预测图像
figure;
plot(1:length(out_train), out_train, '-.*', 'LineWidth', 1.2); 
hold on;
plot(1:length(out_train), predict1, '-', 'LineWidth', 1.2);
plot(1:length(out_train), predict1_GA, '-', 'LineWidth', 1.2);
grid on;
legend('Actual Values','BP','GA-BP');
xlabel('Sample Numbers');
ylabel('Yarn CV');
box on; % 显示所有边框
set(gca,'box','off'); % 关闭图形区域边框
grid off; % 去掉背景网格线
axis normal;

% 测试集预测结果对比
figure;
plot(1:length(out_test), out_test,'-.*', 'LineWidth', 1.2);
hold on;
plot(1:length(out_test), predict2,'-', 'LineWidth', 1.2);
plot(1:length(out_test), predict2_GA,'-', 'LineWidth', 1.2);
grid on;
legend('Actual Values','BP','GA-BP');
xlabel('Sample Numbers');
ylabel('Yarn CV');
box on; % 显示所有边框
set(gca,'box','off'); % 关闭图形区域边框
grid off; % 去掉背景网格线
axis normal;

%% 误差数据
% 训练集误差数据
train_errors = [
    mse_train, rmse_train, mae_train, mre_train, r_train;
    mse_GA_train, rmse_GA_train, mae_GA_train, mre_GA_train, r_GA_train;
];

% 测试集误差数据
test_errors = [
    mse_test, rmse_test, mae_test, mre_test, r_test;
    mse_GA_test, rmse_GA_test, mae_GA_test, mre_GA_test, r_GA_test;
];

%% 定义适应度函数（均方根误差）
function error = fitness_function(pop, inputnum, hiddennum, outputnum, input_train, output_train)

% 提取权重和阈值
w1 = pop(1: inputnum * hiddennum); % 输入层到隐含层权重
B1 = pop(inputnum * hiddennum + 1 : inputnum * hiddennum + hiddennum); % 隐含层阈值
w2 = pop(inputnum * hiddennum + hiddennum + 1 : inputnum * hiddennum...
    + hiddennum + hiddennum * outputnum); % 隐含层到输出层的权重
B2 = pop(inputnum * hiddennum + hiddennum + hiddennum * outputnum + 1 : inputnum * hiddennum...
    + hiddennum + hiddennum * outputnum + outputnum); % 输出层阈值

% 创建BP神经网络
net = newff(input_train, output_train, hiddennum, {'tansig','purelin'},'trainlm');

% 网络权值赋值
net.iw{1,1} = reshape(w1, hiddennum, inputnum); % 保存w1数据（hiddennum * inputnum矩阵）
net.lw{2,1} = reshape(w2, outputnum, hiddennum); % 保存w2数据
net.b{1} = reshape(B1, hiddennum, 1); % 保存B1数据
net.b{2} = reshape(B2, outputnum, 1); % 保存B2数据

% 设置训练参数
net.trainParam.epochs = 20;
net.trainParam.lr = 0.1;
net.trainParam.goal = 0.001;
net.trainParam.showWindow = false;

% 训练
net = train(net, input_train, output_train);

% 预测
an = sim(net, input_train);

% 计算误差
error = sqrt(mean((an - output_train).^2));
error = 1 / error;
% error = abs(an - output_train);
% error = mean(abs(an - output_train));
end
