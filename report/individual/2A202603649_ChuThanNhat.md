# Báo cáo Day 26 · Lái xe hai hệ có người giám sát · Nhánh AV

- Họ tên: Chu Thân Nhất
- MSSV: 2A202603649
- Repo: https://github.com/CTNone/K5-L3-DAY26-ChuThanNhat-2A202603649-VLMVLA-AV

Lấy số đo từ `src/av/results.json` và `src/av/results/*.csv`. Mọi kết quả là **mô phỏng** trên AI20K-AV-SIM (ToyVLM tiêm lỗi, người lái expert, giao thông kịch bản). Mỗi so sánh dưới đây ghi rõ **metric** (tới đích/5, va chạm/5, timeout/5, takeover/lần, reject sau hand-back, `takeover_frac`) và **điều kiện** (τ, thiết kế guard, độ trễ, cổng tuổi, `handback`, lúc ép, split tuning/eval).

## 0. Dự đoán so với kết quả

| TN | Dự đoán (chép từ `results.json`) | Kết quả đo | Đúng / sai | Vì sao |
|---|---|---|---|---|
| A | Hạ τ từ ∞ xuống 0,2 sẽ tăng takeover/lần vì cổng bất định từ chối thêm đề xuất K mẫu bất đồng, đổi lại có thể giảm va chạm nhờ chặn sớm lỗi unsure. | Seed tuning: takeover/lần tăng 5,6 (τ=0,6) → 8,2 (τ=0,2); va chạm vẫn 0/5 ở mọi τ. Seed eval với τ chọn 0,6: tới đích 5/5, va chạm 0/5, takeover/lần 6,0. | Đúng một nửa | Đúng chiều tăng takeover khi hạ τ; sai ở kỳ vọng giảm va chạm vì trên tuning cả 4 mức τ đều 0 va chạm, nên lợi ích an toàn không xuất hiện để đánh đổi. |
| B | Khi tắt cổng τ, bật guard kiểm làn và TTC sẽ giảm va chạm so với không guard vì đề xuất đổi làn nguy hiểm bị từ chối, nhưng takeover/lần tăng do guard từ chối nhiều hơn. | Seed tuning: `none` 3/5, 2 va chạm, 0 takeover; `lane_ttc1.5` 5/5, 0 va chạm, 4,8 takeover/lần. Seed eval với guard chọn `lane_ttc1.5`: tới đích 5/5, va chạm 0/5, takeover/lần 6,0. | Đúng | Guard đọc claim trên giao thông nhận thức được nên chặn được lỗi `confident` (K mẫu cùng sai) mà cổng τ không thấy; cái giá là nhiều takeover hơn không guard. |
| C | Ở độ trễ 2 s, bật cổng tuổi quan sát (stale 1,5 s) sẽ tăng `takeover_frac` và takeover/lần vì đề xuất đang chạy bị coi là cũ khi chờ đề xuất kế tiếp; ở 0,25 s gần như không đổi. | Seed tuning: 0,25 s giống hệt (takeover/lần 7,4; `takeover_frac` 0,355); 2 s bật cổng có `takeover_frac` 0,965 so với 0,285 khi tắt. Seed eval: 2 s bật cổng `takeover_frac` 0,965 so với 0,303 khi tắt. | Đúng | Tuổi quan sát = `latency` + thời gian kể từ lúc đề xuất được tạo; khi `latency` lớn, tuổi vượt `STALE_S` ngay khi nhận hoặc chỉ sau vài bước, nên guard từ chối liên tục và người lái giữ quyền gần cả lượt. |
| E | Sau takeover ép 2 s lúc bận, replan sẽ giảm reject sau hand-back so với resume vì kế hoạch cũ đã lỗi thời, còn lúc vắng hai chế độ gần như nhau về takeover/lần. | Seed eval: bận replan 6,6 takeover/lần và 1,8 reject sau hand-back; bận resume 12,2 và 8,2. Vắng replan 6,2 và 2,6; vắng resume 12,2 và 7,8. | Đúng ở chỗ replan ít takeover/reject hơn; sai ở chỗ hai chế độ không gần nhau lúc vắng (12,2 so với 6,2). | Replan hỏi lại đề xuất mới nên tránh vòng lặp "plan cũ bị stale"; nhưng ít takeover hơn không đồng nghĩa an toàn hơn: bận replan có 1/5 va chạm còn resume 0/5 va chạm (dù 1/5 timeout). |

## 1. Độ bất định và thiết kế guard (TN A, B)

Seed tuning. Mỗi ô: tới đích / va chạm (trên 5), takeover/lần.

| τ | ∞ (tắt) | 0,6 | 0,4 | 0,2 |
|---|---|---|---|---|
| TN A | 5/0, 5,6 | 5/0, 5,6 | 5/0, 6,4 | 5/0, 8,2 |

| Guard | none | contract | lane | lane_ttc1.5 | lane_ttc3 | lane_ttc4.5 |
|---|---|---|---|---|---|---|
| TN B | 3/2, 0,0 | 4/1, 2,2 | 4/1, 4,0 | 5/0, 4,8 | 5/0, 5,6 | 5/0, 5,6 |

- τ được chọn: 0.6. Trên 5 seed eval: tới đích 5/5, va chạm 0/5, takeover/lần 6.0.
- Guard được chọn: lane_ttc1.5. Trên 5 seed eval: tới đích 5/5, va chạm 0/5, takeover/lần 6.0.
- AUROC của độ bất định K mẫu (`tau.info`): chung 0.607, lỗi `unsure` 0.860, lỗi `confident` 0.307 (436 đề xuất, 41 `unsure`, 36 `confident`). Cổng τ thấy lỗi `unsure` vì K mẫu bất đồng làm `vote_uncertainty` cao (AUROC 0.860); nó bỏ sót lỗi `confident` vì cả K mẫu cùng đồng ý một đáp án sai nên độ bất đồng gần 0 (AUROC 0.307, thấp hơn cả ngẫu nhiên).
- Guard bắt được lỗi `confident` là guard kiểm claim theo cảm biến (`lane`/`lane_ttc*`), vì nó kiểm làn đích có tồn tại/ bị chiếm và TTC với xe trước trên giao thông nhận thức được, không phụ thuộc việc K mẫu có đồng ý hay không. Trên tuning, `lane_ttc1.5` đạt 5/5 tới đích, 0 va chạm; `lane` và `contract` vẫn còn 1 va chạm.

## 2. Độ trễ và cổng tuổi quan sát (TN C)

Mỗi ô: tới đích / va chạm / timeout (trên 5), takeover/lần.

| Độ trễ | Tuning, cổng tắt | Tuning, cổng bật | Eval, cổng tắt | Eval, cổng bật |
|---|---|---|---|---|
| 0,25 s | 5/0/0, 7,4 | 5/0/0, 7,4 | 5/0/0, 7,0 | 5/0/0, 7,0 |
| 0,5 s | 5/0/0, 6,4 | 5/0/0, 6,4 | 5/0/0, 6,0 | 5/0/0, 6,0 |
| 1 s | 5/0/0, 3,0 | 3/1/1, 16,0 | 4/1/0, 4,0 | 5/0/0, 16,4 |
| 2 s | 5/0/0, 2,6 | 5/0/0, 1,0 | 4/1/0, 2,4 | 5/0/0, 1,0 |

- Độ trễ cổng tuổi bắt đầu đổi kết quả là **1 s** trên cả hai tập: ở 0,25 s và 0,5 s hai cột giống hệt nhau; ở 1 s, tuning đổi từ 5/0/0 (takeover/lần 3,0) sang 3/1/1 (16,0), còn eval đổi từ 4/1/0 (4,0) sang 5/0/0 (16,4).
- Cái giá của cổng tuổi: ở độ trễ 2 s, seed eval bật cổng có `takeover_frac` 0,965 và thời gian tới đích trung bình 56,89 s, so với tắt cổng là 0,303 và 49,36 s; seed tuning tương ứng 0,965 / 56,90 s so với 0,285 / 49,27 s. Ở độ trễ 1 s, seed eval bật cổng có `takeover_frac` 0,837 và 60,12 s so với 0,345 / 51,31 s khi tắt.
- Cơ chế: tuổi của quan sát mà đề xuất dựa vào bằng `latency` cộng thời gian kể từ lúc đề xuất được tạo. Khi `latency` = 2 s > `STALE_S` = 1,5 s, đề xuất đã "cũ" ngay khi vừa nhận, nên guard luôn thêm `stale`, đề xuất không thể được nhận và người lái giữ quyền gần cả lượt (khoảng 96% số bước). Ở 1 s, đề xuất lúc đầu còn mới nhưng chỉ sau khoảng 0,5 s giữ quyền thì tuổi vượt 1,5 s, nên monitor từ chối và sinh ra nhiều takeover. Ở 0,5 s, đề xuất được làm mới trước khi tuổi kịp vượt ngưỡng, nên cổng không đổi kết quả.

## 3. Trao quyền và dữ liệu (TN E)

Seed eval. Takeover ép 2 s.

| Lúc ép | handback | Tới đích / va chạm / timeout | Takeover/lần | Reject sau hand-back |
|---|---|---|---|---|
| không ép | replan | 5/0/0 | 6,0 | 1,6 |
| bận | replan | 4/1/0 | 6,6 | 1,8 |
| bận | resume | 4/0/1 | 12,2 | 8,2 |
| vắng | replan | 4/1/0 | 6,2 | 2,6 |
| vắng | resume | 4/0/1 | 12,2 | 7,8 |

- So `resume` với `replan`, có đối chứng không ép (seed eval): resume làm takeover/lần tăng khoảng gấp đôi so với replan (12,2 so với 6,6 khi bận; 12,2 so với 6,2 khi vắng) và reject sau hand-back tăng mạnh (8,2 so với 1,8 khi bận; 7,8 so với 2,6 khi vắng). Đối chứng không ép chỉ có 6,0 takeover/lần và 1,6 reject sau hand-back.
- Cơ chế: `resume` khôi phục kế hoạch cũ, mà quan sát của nó đã cũ sau 2 s takeover, nên guard lại từ chối với lý do `stale` (trung bình 5,0 lần/lượt khi bận, 5,4 khi vắng), tạo vòng lặp takeover. `replan` gọi `vlm.restart()` và chờ đề xuất mới nên ít reject `stale` hơn, nhưng đề xuất mới vẫn có thể sai kiểu `confident` và được nhận, nên ít takeover hơn chưa chắc an toàn hơn: bận/ vắng replan đều có 1/5 va chạm, trong khi resume có 0/5 va chạm nhưng 1/5 timeout.
- Dữ liệu (`frames.csv`): 974 khung, 368 khung takeover, 7 đoạn takeover (seed tuning đầu tiên, busy + replan). Nhãn `authority` (`policy`/`human`/`fallback`), cờ `is_takeover` và `segment_id` dùng được như nhãn theo khung kiểu LeRobot để tách dữ liệu sửa lỗi của người và dữ liệu policy, hoặc để học mô hình dự đoán takeover. Một rủi ro khi học từ chúng: các khung takeover là do expert script lái nên phân bố hành động khác policy và chỉ bao phủ các tình huống đã bị từ chối; đồng thời cửa sổ ngay trước takeover trộn khung policy lỗi, dễ tạo nhãn nhiễu nếu dùng "W giây trước takeover" làm nhãn sửa lỗi.

## 4. Giới hạn

Nêu 4 phần mô phỏng, mỗi phần một hệ quả cụ thể cho kết luận ở trên.

1. Hệ 2 (ToyVLM tiêm lỗi): đây không phải VLM thật mà là bộ đề xuất đọc giao thông thật rồi tiêm lỗi `unsure`/`confident`/`contract` với tỉ lệ 25%. Vì vậy AUROC 0.860 cho `unsure` và 0.307 cho `confident` chỉ phản ánh cách tiêm lỗi, không phải phân bố lỗi của một vision-language model thật; kết luận "cổng τ mù với confident" gắn với giả định lỗi `confident` có K mẫu đồng ý.
2. Người lái (expert script): người lái là bộ lập kế hoạch script lái cẩn thận, không có trễ phản xạ và không sai sót. Do đó chi phí takeover (`takeover_frac` lên tới 0,965) và an toàn của các lượt nhiều takeover bị đánh giá lạc quan; các so sánh resume/replan đo mức lỗi thời của kế hoạch chứ không đo kỹ năng người thật.
3. Cảm biến và giao thông kịch bản: cảm biến là danh sách vật thể có nhiễu và rớt 3%, giao thông chạy theo kịch bản và không phản ứng với xe mình. Vì vậy số va chạm/5 và `min_gap` phụ thuộc kịch bản `drive_course`, không suy ra được rủi ro trên đường thật; một số lượt resume có 0 va chạm có thể chỉ vì xe khác không chèn.
4. Độ trễ đặt sẵn: `latency` là tham số đặt (0,25–2 s), không đo trên phần cứng. Kết luận "cổng tuổi bắt đầu đổi kết quả ở 1 s" chỉ đúng với `STALE_S` = 1,5 s và các mức trễ này, không phải ngưỡng phổ quát cho xe thật.

## 5. Bonus

- Giảm tốc thay cho takeover (`guard --fallback`, seed tuning): với `lane_ttc1.5` đạt 5/5 tới đích, 0 va chạm, 0 timeout và 13,4 fallback/lần; `lane` đạt 5/5, 0 va chạm, 13,0 fallback/lần. Ngược lại `contract` chỉ 3/5, 2 va chạm (vì không kiểm làn/TTC), còn `lane_ttc3` và `lane_ttc4.5` đạt 4/5 với 1 timeout (18,4 và 21,6 fallback/lần). So với không fallback, fallback loại bỏ takeover nhưng với ngưỡng TTC quá cao có thể gây timeout.
- D · cửa sổ nhãn (seed tuning): W = 0,5 s có precision 0.21, recall 0.45; W = 1 s precision 0.13, recall 0.58; W = 2 s precision 0.08, recall 0.63; W = 3 s precision 0.06, recall 0.63. Precision giảm khi W tăng vì phần lớn khung trong cửa sổ vẫn là policy đúng, nên nhãn "W giây trước takeover" là nhãn nhiễu cho dữ liệu sửa lỗi.
- F · jerk (seed tuning): không blend, jerk lớn nhất quanh lúc đổi quyền là 146.70 m/s³ so với 11.26 m/s³ phần còn lại (62 lần đổi quyền); có `blend_switch` 0,5 s giảm còn 32.93 m/s³ so với 12.38 m/s³ (63 lần đổi quyền), va chạm 0 ở cả hai. Vậy làm mượt giúp giảm xung lực lúc đổi quyền mà không tăng va chạm.

## Ghi nhận hỗ trợ

Dùng công cụ AI (opencode) để đọc đề, gợi ý cấu trúc code theo docstring, và rà soát lỗi; tự chạy test, thí nghiệm và kiểm lại số đo. Không chép kết quả của người khác.
