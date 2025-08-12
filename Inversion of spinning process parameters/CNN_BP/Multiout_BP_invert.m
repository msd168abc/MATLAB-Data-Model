%% 数据预处理
clc;clear;close all

% 设置随机数种子
rng(15);

% 导入数据
data = xlsread('配棉数据2.xlsx');

% 划分训练集/测试集
labels = data(:, 1:end-5); % 原棉质量指标
features = data(:, end-4:end-2); % 成纱质量指标
prices = data(:, end-1); % 原棉批号单价
stocks = data(:, end); % 原棉批号库存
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
[input_train, ps] = mapminmax(in_train', 0,1);
input_test = mapminmax('apply',in_test', ps);

out_train1 = out_train(:,1); % 纤维平均长度指标
[output_train1, ps1] = mapminmax(out_train1', 0,1);
out_test1 = out_test(:,1);
output_test1 = mapminmax('apply', out_test1', ps1);

out_train2 = out_train(:,6); % 回潮率指标
[output_train2, ps2] = mapminmax(out_train2', 0,1);
out_test2 = out_test(:,6);
output_test2 = mapminmax('apply', out_test2', ps2);

out_train3 = out_train(:,8); % 马克隆值指标
[output_train3, ps3] = mapminmax(out_train3', 0,1);
out_test3 = out_test(:,8);
output_test3 = mapminmax('apply', out_test3', ps3);

out_train4 = out_train(:,13); % 断裂比强度指标
[output_train4, ps4] = mapminmax(out_train4', 0,1);
out_test4 = out_test(:,13);
output_test4 = mapminmax('apply', out_test4', ps4);

output_train = [output_train1; output_train2; output_train3; output_train4];

%% BP预测
num_features = numel(input_train(:,1)); % 输入特征维度
num_labels = size(output_train, 1); % 输出标签维度

% 节点个数
inputnum = num_features;
hiddennum =58;
outputnum = num_labels;

% 创建BP神经网络
bp_net = newff(input_train, output_train, hiddennum,{'tansig', 'purelin'},'trainlm');

% 设置训练参数
bp_net.trainParam.epochs = 100; % 训练步数
bp_net.trainParam.lr = 0.1; % 学习率
bp_net.trainParam.goal = 0.001; % 训练目标

% 网络训练
bp_net = train(bp_net, input_train, output_train);

% BP预测
bp_pred = sim(bp_net, input_test);
BP_pred1 = mapminmax('reverse', bp_pred(1,:)', ps1);
BP_pred2 = mapminmax('reverse', bp_pred(2,:)', ps2);
BP_pred3 = mapminmax('reverse', bp_pred(3,:)', ps3);
BP_pred4 = mapminmax('reverse', bp_pred(4,:)', ps4);

% 计算预测误差
mse1_test = mean((out_test1 - BP_pred1).^2);
rmse1_test = sqrt(mean((out_test1 - BP_pred1).^2));
mae1_test = mean(abs(out_test1 - BP_pred1));
mre1_test = mean(abs((out_test1 - BP_pred1)./ out_test1));
corr1_test = corrcoef(out_test1, BP_pred1);
r1_test = corr1_test(1, 2);

mse2_test = mean((out_test2 - BP_pred2).^2);
rmse2_test = sqrt(mean((out_test2 - BP_pred2).^2));
mae2_test = mean(abs(out_test2 - BP_pred2));
mre2_test = mean(abs((out_test2 - BP_pred2)./ out_test2));
corr2_test = corrcoef(out_test2, BP_pred2);
r2_test = corr2_test(1, 2);

mse3_test = mean((out_test3 - BP_pred3).^2);
rmse3_test = sqrt(mean((out_test3 - BP_pred3).^2));
mae3_test = mean(abs(out_test3 - BP_pred3));
mre3_test = mean(abs((out_test3 - BP_pred3)./ out_test3));
corr3_test = corrcoef(out_test3, BP_pred3);
r3_test = corr3_test(1, 2);

mse4_test = mean((out_test4 - BP_pred4).^2);
rmse4_test = sqrt(mean((out_test4 - BP_pred4).^2));
mae4_test = mean(abs(out_test4 - BP_pred4));
mre4_test = mean(abs((out_test4 - BP_pred4)./ out_test4));
corr4_test = corrcoef(out_test4, BP_pred4);
r4_test = corr4_test(1, 2);

%% 测试集选取部分样本用于参数反演
% 选取的样本组数
select_num = 42;
shadow = 11;

% 用于参数反演的原棉质量指标样本
bp_pred_invert = bp_pred(:,select_num:select_num+shadow);

% 导出数据
save('bp_pred_invert.mat', 'bp_pred_invert');
