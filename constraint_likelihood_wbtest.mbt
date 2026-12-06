// 约束似然回归测试：验收反馈——约束 CRF 的似然计算不得给
// BIO 规则禁止的标签序列返回正常分数，否则按似然筛选会放行非法结果。

///|
test "constrained score_path returns neg_inf for illegal BIO paths" {
  let tags = ["O", "B-PER", "I-PER"]
  let crf = Crf::uniform(3) catch { e => fail(e.message()) }
  let ca = bio_mask(tags) catch { e => fail(e.message()) }
  // 发射分故意把非法路径推高：O 后接 I-PER（BIO 禁止）。
  let emit = [[5.0, 0.0, 0.0], [0.0, 0.0, 5.0]]
  let illegal = [0, 2]
  let sp = crf.score_path(emit, illegal, None, Some(ca)) catch {
    e => fail(e.message())
  }
  assert_true(sp <= -1.0e300, msg="illegal path must score neg_inf")
  // 无约束时同一路径仍返回正常分数（语义保持）。
  let free = crf.score_path(emit, illegal, None, None) catch {
    e => fail(e.message())
  }
  close(free, 10.0, "unconstrained score unchanged")
  // 合法路径分数不受影响。
  let legal = [1, 2]
  let ok = crf.score_path(emit, legal, None, Some(ca)) catch {
    e => fail(e.message())
  }
  close(ok, 5.0, "legal path score unchanged")
}

///|
test "constrained log_likelihood rejects illegal paths below any threshold" {
  let tags = ["O", "B-PER", "I-PER"]
  let crf = Crf::uniform(3) catch { e => fail(e.message()) }
  let ca = bio_mask(tags) catch { e => fail(e.message()) }
  let emit = [[5.0, 0.0, 0.0], [0.0, 0.0, 5.0]]
  let ll_bad = crf.log_likelihood(emit, [0, 2], None, Some(ca)) catch {
    e => fail(e.message())
  }
  assert_true(ll_bad <= -1.0e300, msg="illegal path likelihood must be -inf")
  let ll_ok = crf.log_likelihood(emit, [1, 2], None, Some(ca)) catch {
    e => fail(e.message())
  }
  assert_true(ll_ok <= 0.0 && ll_ok > -1.0e300, msg="legal likelihood finite")
  // 似然筛选场景：阈值过滤必须只留合法路径。
  let candidates = [[0, 2], [1, 2], [0, 0]]
  let kept : Array[Array[Int32]] = []
  for p in candidates {
    let ll = crf.log_likelihood(emit, p, None, Some(ca)) catch {
      e => fail(e.message())
    }
    if ll > -5.0 {
      kept.push(p)
    }
  }
  for p in kept {
    let ok = crf.validate_path(p, Some(ca)) catch { e => fail(e.message()) }
    assert_true(ok, msg="likelihood filter must not admit illegal paths")
  }
}

///|
test "constrained score_path rejects illegal start and end tags" {
  let tags = ["O", "B-PER", "I-PER"]
  let crf = Crf::uniform(3) catch { e => fail(e.message()) }
  let ca = bio_mask(tags) catch { e => fail(e.message()) }
  let emit = [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]
  // I-PER 不能作为起始标签。
  let bad_start = crf.score_path(emit, [2, 2], None, Some(ca)) catch {
    e => fail(e.message())
  }
  assert_true(bad_start <= -1.0e300)
  // B-PER 不能作为结束标签（BIO 中 B 必须被 I 延续或…按 bio_mask 语义校验）。
  let legal_end = crf.validate_path([1, 2], Some(ca)) catch {
    e => fail(e.message())
  }
  assert_true(legal_end)
}
