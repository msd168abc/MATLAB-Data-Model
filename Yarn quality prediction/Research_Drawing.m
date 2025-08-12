clc;clear;close all
%% Pareto前沿的大小变化情况
Pareto_size1 = [6 4	4 4	6 7	9 12 13	10 12 13 10	9 9	13 14 12 13	6 6	7 7	5 7	6 6	6 9	10 11 12 14	17 13 11 14	14 15 17 17 ...
    16 18 19 20	18 17 17 19	17 20 20 19	20 22 20 22	21 20 20 19	20 20 21 23	25 25 24 24	24 25 26 26	26 26 27 28	28 29 30 ...
    28 30 30 29	30 30 29 29	29 29 31 31	32 33 33 34	32 32 33 33	33 34 34 30	30 31 31 32	32 32 32 32	32 30 31 31	31 31 31 ...
    31 32 33 30	31 32 32 32	32 33 33 33	35 33 32 32	32 31 32 34	34 34 34 36	36 36 35 35	35 35 35 35	36 37 38 38	38 38 39 ...
    39 39 39 39	40 40 40 40	40 39 38 38	38 38 40 40	41 42 42 42	42 42 43 43	43 44 44 44	44 43 43 43	43 43 38 39	39 39 39 ...
    40 40 40 40	42 42 42 42	42 43 43 43	41 41 41 41	41 42 43 43	43 39 35 35	35 35 35 35	37 37 38 38	39 39 40 41	41 41 41 ...
    41 39 39 40	41 41 42 43	43 42 42 43	41 40 41 43	43 42 43 43	44 44 47 46	47 47 47 47	48 48 48 47	47 48 49 49	50 49 49 ...
    48 47 47 47	45 45 45 45	45 45 45 45	45 45 45 45	47 47 49 49	50 50 50 50	50
];

figure;
plot(Pareto_size1, '-', 'LineWidth', 1.2);
xlabel('Iterations');
ylabel('Pareto size');
box on; % 显示所有边框
set(gca, 'box', 'off'); % 关闭图形区域边框
grid off; % 去掉背景网格线
axis normal;

%% Pareto前沿的大小变化情况
Pareto_size2 = [4 7 9 7	7 7 6 5	5 5	6 7	9 11 11	14 14 13 8 9 9 9 8 10 10 10	11 13 14 15	15 16 17 17 18 19 ...
    21 21 20 20	22 18 20 19 19 16 17 17 17 16 16 15 9 10 10 11 14 15 17	20 20 20 22 20 18 20 21	20 21 22 ...
    25 21 22 21	20 21 21 19	18 17 13 15	14 15 14 16	18 18 18 20	22 19 19 20	21 24 24 25	25 26 25 25	26 26 ...
    28 28 27 24	25 24 17 18	16 18 18 19	19 20 21 19	19 19 20 22	24 25 23 24	26 25 26 26	19 20 22 22	23 24 ...
    22 22 23 21	21 22 23 25	25 25 25 23	25 26 26 26	27 27 27 27	27 27 27 27	28 29 29 31	32 33 34 32	32 32 ...
    29 30 33 32	32 32 32 32	33 35 33 33	35 38 39 39	39 39 39 40	40 40 41 42	42 42 43 43	45 45 46 46	46 46 ...
    47 46 45 46	46 46 46 46	47 47 44 44	44 42 43 43	43 43 43 46	47 47 47 48	48 49 48 48	50 50 50 50	51 51 ...
    51 51 51 51	51 49 49 49	50 49 50 51	53 51 52 53	53 53 53 53	55 55 55 55	55 55 55 55	55 55
];

figure;
plot(Pareto_size2, '-', 'LineWidth', 1.2);
xlabel('Iterations');
ylabel('Pareto size');
box on; % 显示所有边框
set(gca, 'box', 'off'); % 关闭图形区域边框
grid off; % 去掉背景网格线
axis normal;

%% 不同Hidden Size预测S对比
a1 = [2.8338 2.0933 2.4803];
a2 = [2.6495 2.0422 2.5292];
a3 = [2.5588 1.8714 2.1486];
a4 = [2.7547 2.1190 2.4052];

figure;
plot(a1, 'o-', 'LineWidth', 1.2);
hold on;
plot(a2, 's-', 'LineWidth', 1.2);
plot(a3, 'd-', 'LineWidth', 1.2);
plot(a4, '^-', 'LineWidth', 1.2);
xticks(1:3);
labels = {'Yarn CV', 'Yarn Strength CV', 'Yarn Breaking Strength'};
xticklabels(labels);
legend('Hidden Size = 32','Hidden Size = 64','Hidden Size = 128', 'Hidden Size = 256', ...
    'FontSize', 10, 'Location', 'best');
ylabel('S Values');
box on; % 显示所有边框
set(gca, 'box', 'off'); % 关闭图形区域边框
grid off; % 去掉背景网格线
axis normal;

%% 不同Learning Rate预测S对比
a5 = [2.5588 1.8714 2.1486];
a6 = [2.3349 1.7146 1.9298];
a7 = [1.9682 1.7349 1.8330];
a8 = [3.6391 3.7553 4.9866];

figure;
plot(a5, 'o-', 'LineWidth', 1.2);
hold on;
plot(a6, 's-', 'LineWidth', 1.2);
plot(a7, 'd-', 'LineWidth', 1.2);
plot(a8, '^-', 'LineWidth', 1.2);
ylim([1.5 5.5])
xticks(1:3);
labels = {'Yarn CV', 'Yarn Strength CV', 'Yarn Breaking Strength'};
xticklabels(labels);
legend('Learning Rate = 0.005','Learning Rate = 0.01', 'Learning Rate = 0.05','Learning Rate = 0.1', ...
    'FontSize', 10, 'Location', 'best');
ylabel('S Values');
box on; % 显示所有边框
set(gca, 'box', 'off'); % 关闭图形区域边框
grid off; % 去掉背景网格线
axis normal;

%% 不同Timesteps预测S对比
a9 = [1.8252 1.9892 2.5335];
a10 = [1.8786 1.7040 1.8883];
a11 = [2.5755 1.8725 2.7596];
a12 = [2.9706 1.7900 2.4750];

figure;
plot(a9, 'o-', 'LineWidth', 1.2);
hold on;
plot(a10, 's-', 'LineWidth', 1.2);
plot(a11, 'd-', 'LineWidth', 1.2);
plot(a12, '^-', 'LineWidth', 1.2);
ylim([1.6 3.5])
xticks(1:3);
labels = {'Yarn CV', 'Yarn Strength CV', 'Yarn Breaking Strength'};
xticklabels(labels);
legend('Timesteps = 4','Timesteps = 8', 'Timesteps = 12','Timesteps = 16', ...
    'FontSize', 10, 'Location', 'best');
ylabel('S Values');
box on; % 显示所有边框
set(gca, 'box', 'off'); % 关闭图形区域边框
grid off; % 去掉背景网格线
axis normal;

%% 不同Timesteps预测S对比
a9 = [1.6848 1.8135 2.1430];
a10 = [1.6973 1.6034 1.7175];
a11 = [2.1604 1.7280 2.2645];
a12 = [2.3900 1.6672 2.0951];

figure;
plot(a9, 'o-', 'LineWidth', 1.2);
hold on;
plot(a10, 's-', 'LineWidth', 1.2);
plot(a11, 'd-', 'LineWidth', 1.2);
plot(a12, '^-', 'LineWidth', 1.2);
% 设置y轴范围
ylim([1.5 2.5])
xticks(1:3);
labels = {'条干CV', '单强CV', '断裂强度'};
xticklabels(labels);
legend('w = 4','w = 8', 'w = 12','w = 16', ...
    'FontSize', 10, 'Location', 'best');
ylabel('S值');
box on; % 显示所有边框
set(gca, 'box', 'off'); % 关闭图形区域边框
grid off; % 去掉背景网格线
axis normal;

%% 不同Batch Size预测S对比
a13 = [2.5737 2.0129 2.1125];
a14 = [2.5588 1.8714 2.1486];
a15 = [2.2932 1.7148 1.7596];
a16 = [2.6453 1.6253 2.0206];

figure;
plot(a13, 'o-', 'LineWidth', 1.2);
hold on;
plot(a14, 's-', 'LineWidth', 1.2);
plot(a15, 'd-', 'LineWidth', 1.2);
plot(a16, '^-', 'LineWidth', 1.2);
ylim([1.6 2.8])
xticks(1:3);
labels = {'Yarn CV', 'Yarn Strength CV', 'Yarn Breaking Strength'};
xticklabels(labels);
legend('Batch Size = 32','Batch Size = 64', 'Batch Size = 128','Batch Size = 256', ...
    'FontSize', 10, 'Location', 'best');
ylabel('S Values');
box on; % 显示所有边框
set(gca, 'box', 'off'); % 关闭图形区域边框
grid off; % 去掉背景网格线
axis normal;

%% 不同输入时间步长预测RMSE对比
step1 = [0.9928	0.9504	0.9953];
step3 = [0.6847	0.7637	0.8637];
step6 = [0.5581	0.6999	0.6683];
step9 = [0.6611	0.6993	0.6895];
step12 = [0.5662 0.4575 0.5452];
step15 = [0.6414 0.6962	0.7331];

figure;
plot(step1, 'o-', 'LineWidth', 0.8);
hold on;
plot(step3, 's-', 'LineWidth', 0.8);
plot(step6, 'd-', 'LineWidth', 0.8);
plot(step9, '^-', 'LineWidth', 0.8);
plot(step12, 'v-', 'LineWidth', 0.8);
plot(step15, 'p-', 'LineWidth', 0.8);
xticks(1:3);
labels = {'条干\it{CV}', '单强\it{CV}', '断裂强度', 'FontSize', 10};  % 使用 \it 命令设置为斜体
xticklabels(labels);
legend('Original LSTM','时间步长=3', '时间步长=6', '时间步长=9', '时间步长=12', '时间步长=15', 'FontSize', 10);
ylabel('预测\it{RMSE}值', 'FontSize', 10);
box on; % 显示所有边框
set(gca, 'box', 'off'); % 关闭图形区域边框
grid off; % 去掉背景网格线
axis normal;

% 在指定位置添加斜体文本
for i = 1:numel(labels)
    if strcmp(labels{i}, '\it{CV}')
        text(i, min(ylim), labels{i}, 'Interpreter', 'tex', 'VerticalAlignment',...
            'bottom', 'HorizontalAlignment', 'center', 'FontSize', 10, 'FontAngle', 'italic');
    end
end
% 在指定位置添加斜体文本
for i = 1:numel(labels)
    if strcmp(labels{i}, '\it{RMSE}')
        text(i, min(ylim), labels{i}, 'Interpreter', 'tex', 'VerticalAlignment',...
            'bottom', 'HorizontalAlignment', 'center', 'FontSize', 10, 'FontAngle', 'italic');
    end
end

%% 灰色关联度方块热力图
gray_gamma_values = [0.636460723463084 0.593529286393608 0.717764821673530 0.665268967965130 ...
    0.535204232618560 0.633595250481163 0.615112595449333 0.632203687784319 0.673664098022565 ...
    0.595714703627862 0.661270120019411 0.550637718320344 0.764057037034744 0.576874197242728 ...
    0.649700413723542 0.583178755905066 0.678639449945398;
0.639098046688843 0.648402570793283	0.642798114140683 0.655694229052621	0.571015398859676 ...
0.652337338301567 0.663328409164623	0.664031425775284 0.683879097593636	0.620029277882666 ...
0.646914581180546 0.627953140767506	0.621844389028572 0.679517455379272	0.666356423030365 ...
0.664503981347589 0.573586430238160;
0.654293582955146 0.666461371066867	0.626383026033491 0.631264063034988	0.583106660231542 ...
0.642673544542136 0.659032160006961	0.632869343536802 0.677839696022431	0.634708671988446 ...
0.627183408706979 0.617679223916735	0.598754079845507 0.678524846070655	0.637279602951452 ...
0.697129587059026	0.536013513851130];

xname = {'纤维平均长度','纤维整齐度','纤维断裂比强度','马克隆值','纤维伸长率','细度','杂质粒数','杂质面积',...
    '反射率','黄色深度','成熟度','纤维棉结','含杂率','短绒率','回潮率','含糖量','异纤量'};
yname = {'条干CV','单强CV','断裂强度'};
h = heatmap(xname,yname,gray_gamma_values);
h.CellLabelFormat = '%0.4f';
colormap(gca, 'parula')

%% 训练集不同核函数SVR预测误差
% rng(8);条干CV2.xlsx;关联度阈值0.65;训练集/测试集划分比例0.8
% Initialize data points
D1 = [1.09311543106703 1.04552160717368 0.693667746970113 0.0501992624818334 0.506501749462283];
D2 = [0.433500858238732 0.658407820608726 0.311044182417779 0.0247172134417902 0.847955067211282];
D3 = [0.327844765091283 0.572577300537912 0.296338068008436 0.0228362512430124 0.875239854835636];
P1 = [D1; D2; D3];

% Spider plot
spider_plot(P1, ...
    'AxesLabels', {'MSE', 'RMSE', 'MAE', 'MRE', 'r'},... % 设置轴标签(列指标)
    'AxesInterval', 3,...  % 设置轴的间隔数量
    'AxesShaded', 'off',...  % 不填充轴之间的颜色
    'AxesLabelsEdge', 'none',...  % 标签不显示在轴的边缘
    'AxesLabelsOffset', 0.16,...  % 设置轴标签与外围的偏移量
    'AxesLimits', [0, 0, 0, 0, 0; 1.2, 1.2, 0.8, 0.06, 1],...  % 设置轴的取值范围
    'AxesWebType', 'circular',...  % 设置蜘蛛图的类型为圆形
    'FillOption', {'on', 'on', 'on'},...  % 填充每个指标的区域
    'FillTransparency', [0.1, 0.1, 0.1],...  % 设置填充区域的透明度
    'LabelFontSize', 12);  % 设置数据标签的字体大小

% Title and Legend settings
% title(sprintf('训练集条干CV指标预测误差'),...
%     'FontSize', 12);
legend('Linear Kernel','Polynomial Kernel','Gaussian Kernel', 'Location', 'northeast', 'FontSize', 8);

%% 测试集不同核函数SVR预测误差
% rng(8);条干CV2.xlsx;关联度阈值0.65;训练集/测试集划分比例0.8
% Initialize data points
D5 = [1.01385189967194 1.00690213013577 0.694331504428277 0.0514031886478263 0.490839833734184];
D6 = [0.404233296176799	0.635793438293287 0.334640261775468	0.0270172791283136 0.846648331757650];
D7 = [0.318845257287365	0.564663844501634 0.283704654995844	0.0226497780267027 0.875876215640075];
P2 = [D5; D6; D7];

% Spider plot
spider_plot(P2, ...
    'AxesLabels', {'MSE', 'RMSE', 'MAE', 'MRE', 'r'},... % 设置轴标签(列指标)
    'AxesInterval', 3,...  % 设置轴的间隔数量
    'AxesShaded', 'off',...  % 不填充轴之间的颜色
    'AxesLabelsEdge', 'none',...  % 标签不显示在轴的边缘
    'AxesLabelsOffset', 0.16,...  % 设置轴标签与外围的偏移量
    'AxesLimits', [0, 0, 0, 0, 0; 1.2, 1.2, 0.8, 0.06, 1],...  % 设置轴的取值范围
    'AxesWebType', 'circular',...  % 设置蜘蛛图的类型为圆形
    'FillOption', {'on', 'on', 'on'},...  % 填充每个指标的区域
    'FillTransparency', [0.1, 0.1, 0.1],...  % 设置填充区域的透明度
    'LabelFontSize', 12);  % 设置数据标签的字体大小

% Title and Legend settings
% title(sprintf('测试集条干CV指标预测误差'),...
%     'FontSize', 12);
legend('Linear Kernel','Polynomial Kernel','Gaussian Kernel', 'Location', 'northeast', 'FontSize', 8);

%% 训练集PSO-SVR/PSO-mixedSVR预测误差
% rng(8);条干CV2.xlsx;关联度阈值0.65;训练集/测试集划分比例0.8
% Initialize data points
D9 = [0.318037226724977	0.563947893625800 0.297023208300370	0.0230679335488794 0.879831354410401];
D10 = [0.317988743404851 0.563904906349334 0.289145893786283 0.0224767107433177	0.880475652596784];
P3 = [D9; D10];

% Spider plot
spider_plot(P3, ...
    'AxesLabels', {'MSE', 'RMSE', 'MAE', 'MRE', 'r'},... % 设置轴标签(列指标)
    'AxesInterval', 3,...  % 设置轴的间隔数量
    'AxesShaded', 'off',...  % 不填充轴之间的颜色
    'AxesLabelsEdge', 'none',...  % 标签不显示在轴的边缘
    'AxesLabelsOffset', 0.16,...  % 设置轴标签与外围的偏移量
    'AxesLimits', [0, 0, 0, 0, 0; 0.5, 0.7, 0.4, 0.04, 1],...  % 设置轴的取值范围
    'AxesWebType', 'circular',...  % 设置蜘蛛图的类型为圆形
    'FillOption', {'on', 'on'},...  % 填充每个指标的区域
    'FillTransparency', [0.1, 0.1],...  % 设置填充区域的透明度
    'LabelFontSize', 12);  % 设置数据标签的字体大小

% Title and Legend settings
% title(sprintf('训练集条干CV指标预测误差'),...
%     'FontSize', 12);
legend('PSO-SVR','PSO-mixedSVR', 'Location', 'northeast', 'FontSize', 8);

%% 测试集PSO-SVR/PSO-mixedSVR预测误差
% rng(8);条干CV2.xlsx;关联度阈值0.65;训练集/测试集划分比例0.8
% Initialize data points
D11 = [0.318692326411999 0.564528410633158 0.284030124302352 0.0226726672385764	0.876357951322316];
D12 = [0.103811833364364 0.322198437867666 0.225624311005781 0.0176869548478702	0.960110820697419];
P4 = [D11; D12];

% Spider plot
spider_plot(P4, ...
    'AxesLabels', {'MSE', 'RMSE', 'MAE', 'MRE', 'r'},... % 设置轴标签(列指标)
    'AxesInterval', 3,...  % 设置轴的间隔数量
    'AxesShaded', 'off',...  % 不填充轴之间的颜色
    'AxesLabelsEdge', 'none',...  % 标签不显示在轴的边缘
    'AxesLabelsOffset', 0.16,...  % 设置轴标签与外围的偏移量
    'AxesLimits', [0, 0, 0, 0, 0; 0.5, 0.7, 0.4, 0.04, 1],...  % 设置轴的取值范围
    'AxesWebType', 'circular',...  % 设置蜘蛛图的类型为圆形
    'FillOption', {'on', 'on'},...  % 填充每个指标的区域
    'FillTransparency', [0.1, 0.1],...  % 设置填充区域的透明度
    'LabelFontSize', 12);  % 设置数据标签的字体大小

% Title and Legend settings
% title(sprintf('测试集条干CV指标预测误差'),...
%     'FontSize', 12);
legend('PSO-SVR','PSO-mixedSVR', 'Location', 'northeast', 'FontSize', 8);

%% 训练集PSO-SVR预测误差
% rng(8);环锭纺纱数据2.xlsx;关联度阈值0.65;训练集/测试集划分比例0.8
% Initialize data points
D13 = [0.192505679383060 0.438754691579543 0.236219892029769 0.0246976192347142	0.909774823304291];
D14 = [0.272037802201423 0.521572432363352 0.285361783381242 0.0170486242061165	0.954034132614720];
P5 = [D13; D14];

% Spider plot
spider_plot(P5, ...
    'AxesLabels', {'MSE', 'RMSE', 'MAE', 'MRE', 'r'},... % 设置轴标签(列指标)
    'AxesInterval', 3,...  % 设置轴的间隔数量
    'AxesShaded', 'off',...  % 不填充轴之间的颜色
    'AxesLabelsEdge', 'none',...  % 标签不显示在轴的边缘
    'AxesLabelsOffset', 0.14,...  % 设置轴标签与外围的偏移量
    'AxesLimits', [0, 0, 0, 0, 0; 0.4, 0.6, 0.4, 0.04, 1],...  % 设置轴的取值范围
    'AxesWebType', 'circular',...  % 设置蜘蛛图的类型为圆形
    'FillOption', {'on', 'on'},...  % 填充每个指标的区域
    'FillTransparency', [0.1, 0.1],...  % 设置填充区域的透明度
    'LabelFontSize', 12);  % 设置数据标签的字体大小

% Title and Legend settings
title(sprintf('训练集其他成纱质量指标预测误差'),...
    'FontSize', 12);
legend('Yarn Strength CV', 'Yarn Breaking Strength', 'Location', 'northwest', 'FontSize', 10);

%% 测试集PSO-SVR预测误差
% rng(8);环锭纺纱数据2.xlsx;关联度阈值0.65;训练集/测试集划分比例0.8
% Initialize data points
D15 = [0.171552469232185 0.414188929393562 0.228341953290732 0.0238735967444499	0.911905841763784];
D16 = [0.303492066765503 0.550901140646399 0.315156835094606 0.0188444081784699	0.945484646184013];
P6 = [D15; D16];

% Spider plot
spider_plot(P6, ...
    'AxesLabels', {'MSE', 'RMSE', 'MAE', 'MRE', 'r'},... % 设置轴标签(列指标)
    'AxesInterval', 4,...  % 设置轴的间隔数量
    'AxesShaded', 'off',...  % 不填充轴之间的颜色
    'AxesDisplay', 'one',...  % 所有轴共用同一组标签
    'AxesLabelsEdge', 'none',...  % 标签不显示在轴的边缘
    'AxesLabelsOffset', 0.14,...  % 设置轴标签与外围的偏移量
    'AxesLimits', [0, 0, 0, 0, 0; 0.4, 0.6, 0.4, 0.04, 1],...  % 设置轴的取值范围
    'AxesWebType', 'circular',...  % 设置蜘蛛图的类型为圆形
    'FillOption', {'on', 'on'},...  % 填充每个指标的区域
    'FillTransparency', [0.1, 0.1],...  % 设置填充区域的透明度
    'LabelFontSize', 12);  % 设置数据标签的字体大小

% Title and Legend settings
title(sprintf('测试集其他成纱质量指标预测误差'),...
    'FontSize', 12);
legend('Yarn Strength CV', 'Yarn Breaking Strength', 'Location', 'northwest', 'FontSize', 10);

%% 纤维平均长度参数反演结果对比
xian_act = [29.48 29.00 29.49 28.87 28.87 29.49 28.87 29.04 27.70 29.48 29.68 28.87...
    28.87 28.87 28.87 28.20 29.28 29.27 29.00 31.50];
xian_GA = [31.134 30.413 30.853 29.439 30.316 30.235 28.445 28.349 30.336 30.130 29.114 30.437... 
    29.383 30.939 28.319 30.410 28.242 28.864 29.968 30.787];
xian_IGA = [30.487 29.256 29.363 30.633 29.344 30.593 29.367 29.035 30.746 28.549 30.201 28.861... 
    31.295 30.732 28.641 31.432 29.590 30.235 29.313 30.942];

figure;
plot(1:length(xian_act), xian_act,'-.*', 'LineWidth', 1.2);
hold on;
plot(1:length(xian_GA), xian_GA,'-', 'LineWidth', 1.2);
plot(1:length(xian_GA), xian_IGA,'-', 'LineWidth', 1.2);
grid on;
legend('Actual Values','Inversion Values of GA','Inversion Values of IGA');
xlabel('Sample Numbers');
ylabel('Average Fiber Length');
box on; % 显示所有边框
set(gca,'box','off'); % 关闭图形区域边框
grid off; % 去掉背景网格线
axis normal;

%% 回潮率参数反演结果对比
hui_act = [6.88 5.97 6.48 6.20 6.00 6.58 5.82 6.30 5.40 6.60 6.93 5.90 6.00... 
    6.10 6.00 5.92 6.60 6.40 6.00 6.22];
hui_GA = [6.626 5.730 6.547 6.589 5.819 6.226 5.484 5.915 5.124 6.886 6.503 5.581 6.372...
    6.248 5.519 5.843 6.945 5.986 5.851 6.657];
hui_IGA = [6.784 5.560 6.218 6.430 5.794 6.314 5.582 6.827 5.844 6.489 6.804 5.658 5.811... 
    6.021 5.850 5.843 6.202 6.151 5.897 6.932];

figure;
plot(1:length(hui_act), hui_act,'-.*', 'LineWidth', 1.2);
hold on;
plot(1:length(hui_GA), hui_GA,'-', 'LineWidth', 1.2);
plot(1:length(hui_GA), hui_IGA,'-', 'LineWidth', 1.2);
grid on;
legend('Actual Values','Inversion Values of GA','Inversion Values of IGA');
xlabel('Sample Numbers');
ylabel('Moisture Regain');
box on; % 显示所有边框
set(gca,'box','off'); % 关闭图形区域边框
grid off; % 去掉背景网格线
axis normal;

%% 马克隆值参数反演结果对比
make_act = [4.56 4.36 4.55 4.40 4.30 4.62 4.28 4.41 3.90 4.56 4.53 4.24 4.40...
    4.40 4.12 4.06 4.26 4.30 4.34 4.23];
make_GA = [4.668 4.614 4.482 4.460 4.317 4.865 4.032 4.683 3.724 4.793 4.643 4.527 4.138... 
    4.082 4.311 4.237 4.339 4.351 4.165 4.302];
make_IGA = [4.517 4.548 4.515 4.480 4.242 4.591 4.515 4.488 4.179 4.479 4.616 4.068 4.258... 
    4.331 3.899 4.273 4.321 4.010 4.126 4.219];

figure;
plot(1:length(make_act),make_act,'-.*', 'LineWidth', 1.2);
hold on;
plot(1:length(make_GA), make_GA,'-', 'LineWidth', 1.2);
plot(1:length(make_GA), make_IGA,'-', 'LineWidth', 1.2);
grid on;
legend('Actual Values','Inversion Values of GA','Inversion Values of IGA');
xlabel('Sample Numbers');
ylabel('Micronaire Value');
box on; % 显示所有边框
set(gca,'box','off'); % 关闭图形区域边框
grid off; % 去掉背景网格线
axis normal;

%% 不同反演算法MRE对比
a17 = [3.837 4.773 3.929];
a18 = [3.410 4.155 3.037];

figure;
plot(a17, 'o-', 'LineWidth', 1.2);
hold on;
plot(a18, 's-', 'LineWidth', 1.2);
ylim([3 5.2])
xticks(1:3);
labels = {'Average Fiber Length', 'Moisture Regain', 'Micronaire Value'};
xticklabels(labels);
legend('GA', 'IGA', 'FontSize', 10, 'Location', 'best');
ylabel('MRE/%');
box on; % 显示所有边框
set(gca, 'box', 'off'); % 关闭图形区域边框
grid off; % 去掉背景网格线
axis normal;
